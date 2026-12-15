"""
Windows compatibility shim for LookAtMyQuant's runtime_cuda.

Problems fixed here (all encountered on Windows + CPython 3.10 + torch 2.7.1):

1. os.pread does not exist on Windows (POSIX-only syscall). codec.py uses it
   heavily for streaming the Qwen4 n-gram table.
2. triton.constexpr_function was removed in triton 3.3 (used by inkling/gemv.py).
3. torch's _CudaDeviceProperties on Windows lacks memory_clock_rate /
   memory_bus_width, which inkling/tuning.py reads.

Design note for (1): the naive "seek + read under a per-fd lock" shim still
corrupts reads, because CPython's os.read on Windows shares one CRT file
offset per fd, and a ThreadPoolExecutor issues concurrent preads on the same
fd. Restoring the saved position is also racy. The robust fix is to perform
the read through a *separate* file handle obtained with os.dup(), so the
shared offset is never touched at all.

Usage: import this module BEFORE importing runtime_cuda.
"""

import os
import threading

if not hasattr(os, "pread"):
    # Windows: os.dup shares the CRT file offset with the original fd, so dup
    # cannot make concurrent reads safe. Independent os.open() handles are
    # required. We record fd -> path by wrapping os.open, then serve each
    # os.pread call from a pooled independent handle.
    _paths = {}
    _pools = {}
    _pool_guard = threading.Lock()

    _orig_open = os.open

    def _open_tracking(path, flags, mode=0o777, *, dir_fd=None):
        if dir_fd is None:
            fd = _orig_open(path, flags, mode)
        else:
            fd = _orig_open(path, flags, mode, dir_fd=dir_fd)
        try:
            with _pool_guard:
                _paths[fd] = os.fspath(path)
        except Exception:
            pass
        return fd

    os.open = _open_tracking

    def _pread(fd, n, offset):
        """os.pread replacement using an independent handle per read."""
        if n <= 0:
            return b""
        with _pool_guard:
            path = _paths.get(fd)
            pool = _pools.setdefault(fd, [])
            h = pool.pop() if pool else None
        if path is None:
            raise OSError(
                f"os.pread shim: fd {fd} was not opened through os.open(); cannot reopen it"
            )
        if h is None:
            h = _orig_open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            own = True
        else:
            own = False
        try:
            os.lseek(h, offset, os.SEEK_SET)
            chunks = []
            remaining = n
            while remaining > 0:
                b = os.read(h, remaining)
                if not b:
                    break
                chunks.append(b)
                remaining -= len(b)
            return b"".join(chunks)
        finally:
            if own:
                os.close(h)
            else:
                with _pool_guard:
                    pool.append(h)

    os.pread = _pread
    print("[wincompat] installed os.pread shim (tracked fd -> independent handle)", flush=True)
else:
    print("[wincompat] os.pread already available, no shim needed", flush=True)


# --- triton.constexpr_function back-compat ---
# runtime_cuda/inkling/gemv.py uses @triton.constexpr_function, which triton
# 3.3 no longer provides (removed after 3.2). The decorated helpers there are
# plain Python functions evaluated at compile time with int arguments, so a
# pass-through decorator preserves the behaviour.
#
# Triton additionally refuses to let @triton.jit kernels reference module-level
# non-constexpr globals (that is what _suffix_bits becomes without the
# decorator). TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1 restores the older, more
# permissive behaviour. It must be set before triton compiles anything.
import os as _os_env

_os_env.environ.setdefault("TRITON_ALLOW_NON_CONSTEXPR_GLOBALS", "1")

try:
    import triton

    if not hasattr(triton, "constexpr_function"):

        def constexpr_function(fn):
            """Stand-in for the removed triton.constexpr_function.

            Triton 3.2 unwrapped constexpr arguments to plain Python values
            before running the helper body (which uses len()/sum()/divmod())
            and re-wrapped the result. We reproduce that. The wrapper must NOT
            use functools.wraps: triton inspects the decorated function's
            source, and the original body has to stay visible to it, so we keep
            __wrapped__ and the original code object intact instead.
            """
            from triton.language import constexpr as _ce

            def wrapper(*args, **kwargs):
                def unwrap(v):
                    return v.value if isinstance(v, _ce) else v

                out = fn(*[unwrap(a) for a in args], **{k: unwrap(v) for k, v in kwargs.items()})
                return _ce(out) if isinstance(out, (int, float, bool)) else out

            wrapper.__wrapped__ = fn
            wrapper.__name__ = getattr(fn, "__name__", "constexpr_function")
            wrapper.__module__ = getattr(fn, "__module__", __name__)
            wrapper.__doc__ = getattr(fn, "__doc__", None)
            wrapper.__qualname__ = getattr(fn, "__qualname__", wrapper.__name__)
            return wrapper

        triton.constexpr_function = constexpr_function
        try:
            import triton.language as _tl

            if not hasattr(_tl, "constexpr_function"):
                _tl.constexpr_function = constexpr_function
        except Exception:
            pass
        print("[wincompat] installed triton.constexpr_function shim", flush=True)
    else:
        print("[wincompat] triton.constexpr_function already present", flush=True)
except Exception as exc:  # pragma: no cover
    print(f"[wincompat] triton constexpr shim skipped: {exc}", flush=True)


# --- triton 3.3 constexpr back-compat: indexing / iteration / len ---
# runtime_cuda's Qwen4 kernels pass constexpr *tuples* around, e.g.
#     HEADS: tl.constexpr = (H_KV, N_REP, R_PAD, D, D_PAD)
#     N_REP: tl.constexpr = HEADS[1]
#     ... _tiles(..., *HEADS, *PRECISION, ...)
# triton 3.2's constexpr supported __getitem__ / __iter__ / __len__ by
# delegating to the wrapped value; 3.3 dropped them.
#
# IMPORTANT: adding __iter__ to constexpr also changes how triton's own code
# generator classifies the value, and visit_Starred then fails its
# `isinstance(args, language.core.tuple)` assertion. So we must NOT touch the
# class used inside kernel compilation. Instead we convert constexpr tuples to
# plain Python tuples *before* they reach the kernel, at the launch boundary.
# That keeps triton's internal typing intact while giving the kernels ordinary
# tuples to star-unpack.
try:
    from triton.language import constexpr as _CE

    if not hasattr(_CE, "__getitem__"):

        def _ce_getitem(self, key):
            return _CE(self.value[key])

        def _ce_len(self):
            return len(self.value)

        _CE.__getitem__ = _ce_getitem
        _CE.__len__ = _ce_len
        # Deliberately no __iter__: it would break triton's visit_Starred.
        print("[wincompat] restored constexpr __getitem__/__len__ (no __iter__)", flush=True)
    else:
        print("[wincompat] constexpr already supports indexing", flush=True)
except Exception as exc:  # pragma: no cover
    print(f"[wincompat] constexpr sequence patch skipped: {exc}", flush=True)


# --- triton 3.3 visit_Starred: allow constexpr tuples ---
# compiler/code_generator.py:
#     def visit_Starred(self, node):
#         args = self.visit(node.value)
#         assert isinstance(args, language.core.tuple)
#         return args.values
# runtime_cuda's Qwen4 attention kernels keep their meta-parameters as
# *constexpr tuples* (HEADS, PRECISION, SELECTION, RING) and star-unpack them
# into the callee: `_tiles(..., *HEADS, *PRECISION, ...)`. With triton 3.3 that
# value arrives as language.constexpr, not language.tuple, so the assertion
# fires. Accept a constexpr whose payload is a tuple as well.
try:
    from triton.compiler import code_generator as _cg
    from triton.language import core as _core

    if not getattr(_cg.CodeGenerator.visit_Starred, "_wincompat", False):
        _orig_visit_starred = _cg.CodeGenerator.visit_Starred

        def _visit_starred(self, node):
            args = self.visit(node.value)
            if isinstance(args, _core.constexpr) and isinstance(args.value, tuple):
                # Expand to a plain list so visit_Call's chain.from_iterable
                # splices the elements into the argument list.
                return list(args.value)
            return _orig_visit_starred(self, node)

        _visit_starred._wincompat = True
        _cg.CodeGenerator.visit_Starred = _visit_starred
        print("[wincompat] patched triton visit_Starred for constexpr tuples", flush=True)
    else:
        print("[wincompat] visit_Starred patch already applied", flush=True)
except Exception as exc:  # pragma: no cover
    print(f"[wincompat] visit_Starred patch skipped: {exc}", flush=True)


# --- triton 3.3 nested-tuple assignment ---
# compiler/code_generator.py's _apply_to_tuple_values does
#     vals = [fn(v) for v in value]
#     types = [v.type for v in vals]
# which assumes every element is a triton value. runtime_cuda's Qwen4 kernels
# assign nested plain tuples of Python ints, e.g.
#     ((sqb, sqh, sqt, sqd), (skb, skh, skn, skd), ...) = strides
# and for those the inner element after fn() may still be a bare int (or a
# nested language.tuple), so `.type` raises AttributeError("'str' object has no
# attribute 'type'"). Make the type collection tolerant.
try:
    from triton.compiler import code_generator as _cg2
    from triton.language import core as _core2

    def _apply_to_tuple_values(value, fn):
        """Tolerant version of triton's helper (handles nested plain tuples)."""
        if _cg2._is_namedtuple(type(value)):
            fields = value._fields
        elif isinstance(value, _core2.tuple):
            fields = value.type.fields
        else:
            assert False, f"Unsupported type {type(value)}"

        vals = [fn(v) for v in value]

        types = []
        for v in vals:
            t = getattr(v, "type", None)
            if t is None:
                if isinstance(v, _core2.tuple):
                    t = v.type
                else:
                    t = _core2.constexpr(v).type
            types.append(t)
        return _core2.tuple(vals, _core2.tuple_type(types, fields))

    _apply_to_tuple_values._wincompat = True
    _cg2._apply_to_tuple_values = _apply_to_tuple_values

    # visit_Assign's nested _sanitize_value closes over the *module-level* name,
    # but it resolved it at function-definition time in some triton builds, so
    # also replace visit_Assign with a version that calls our helper explicitly.
    if not getattr(_cg2.CodeGenerator.visit_Assign, "_wincompat", False):
        import ast as _ast

        def _visit_assign(self, node):
            def _sanitize_value(value):
                if isinstance(value, _core2.tuple):
                    return _apply_to_tuple_values(value, _sanitize_value)
                native_nontensor_types = (_core2.dtype, _core2.tuple)
                value = _cg2._unwrap_if_constexpr(value)
                if (
                    value is not None
                    and not _cg2._is_triton_value(value)
                    and not isinstance(value, native_nontensor_types)
                ):
                    value = _cg2.semantic.to_tensor(value, self.builder)
                return value

            values = _sanitize_value(self.visit(node.value))
            targets = [node.target] if isinstance(node, _ast.AnnAssign) else node.targets
            assert len(targets) == 1
            self.assignTarget(targets[0], values)

        _visit_assign._wincompat = True
        _cg2.CodeGenerator.visit_Assign = _visit_assign
        print("[wincompat] patched triton _apply_to_tuple_values + visit_Assign", flush=True)
    else:
        print("[wincompat] visit_Assign patch already applied", flush=True)

    # assignTarget handles only a flat tuple target:
    #     for i, name in enumerate(target.elts):
    #         self.set_value(self.visit(name), value.values[i])
    # For a nested target like ((a, b, c, d), (e, f, g, h), ...) = strides the
    # inner element is itself an ast.Tuple, so self.visit(name) returns a
    # language.tuple and set_value() tries to register it as a variable name.
    # Recurse instead.
    if not getattr(_cg2.CodeGenerator.assignTarget, "_wincompat", False):
        _orig_assign_target = _cg2.CodeGenerator.assignTarget

        def _assign_target(self, target, value):
            import ast as _ast2

            if isinstance(target, _ast2.Tuple):
                assert target.ctx.__class__.__name__ == "Store"
                for i, elt in enumerate(target.elts):
                    _assign_target(self, elt, value.values[i])
                return
            return _orig_assign_target(self, target, value)

        _assign_target._wincompat = True
        _cg2.CodeGenerator.assignTarget = _assign_target
        print("[wincompat] patched triton assignTarget for nested tuple targets", flush=True)
    else:
        print("[wincompat] assignTarget patch already applied", flush=True)
except Exception as exc:  # pragma: no cover
    print(f"[wincompat] _apply_to_tuple_values patch skipped: {exc}", flush=True)
# triton/runtime/jit.py's dependencies finder does
#     self.local_names |= set(target)
# where visit_Tuple returns a *list* of visited elements. With a nested tuple
# target (e.g. `(a, (b, c)) = ...`) an element is itself a list, so set()
# raises "TypeError: unhashable type: 'list'". Flatten the list before set().
try:
    import triton.runtime.jit as _tjit

    _finder_cls = getattr(_tjit, "_DepFinder", None)
    if _finder_cls is None:
        # locate the class defining visitAssnTarget
        for _name in dir(_tjit):
            _obj = getattr(_tjit, _name)
            if isinstance(_obj, type) and hasattr(_obj, "visitAssnTarget"):
                _finder_cls = _obj
                break

    if _finder_cls is not None and not getattr(_finder_cls, "_wincompat_flatten", False):

        def _visit_assn_target(self, node):
            target = self.visit(node)

            def _flat(x):
                if isinstance(x, list):
                    for item in x:
                        yield from _flat(item)
                elif x is not None:
                    yield x

            if isinstance(target, list):
                self.local_names |= set(_flat(target))
            elif target is not None:
                self.local_names.add(target)

        _finder_cls.visitAssnTarget = _visit_assn_target
        _finder_cls._wincompat_flatten = True
        print("[wincompat] patched triton AST visitor for nested tuple targets", flush=True)
    else:
        print("[wincompat] triton AST visitor patch not needed", flush=True)
except Exception as exc:  # pragma: no cover
    print(f"[wincompat] AST visitor patch skipped: {exc}", flush=True)


# --- torch CUDA device-property back-compat ---
# runtime_cuda/inkling/tuning.py reads p.memory_clock_rate / p.memory_bus_width
# to compute theoretical DRAM bandwidth. Windows torch builds may not expose
# those fields, and torch._C._CudaDeviceProperties is a C type that rejects
# setattr. So patch tuning.gpu_info itself with an equivalent implementation
# that tolerates missing fields (mem_gbs is stored on GpuInfo and never read).
try:
    import torch

    if not hasattr(torch.cuda.get_device_properties(0), "memory_clock_rate"):
        from runtime_cuda.inkling import tuning as _tuning

        _L1_PER_SM_KB = getattr(_tuning, "L1_PER_SM_KB", {})
        _GpuInfo = _tuning.GpuInfo

        def _gpu_info(device=None):
            idx = torch.cuda.current_device() if device is None else device
            p = torch.cuda.get_device_properties(idx)
            cc = (p.major, p.minor)
            l1 = _L1_PER_SM_KB.get(cc, round(p.shared_memory_per_multiprocessor / 1024 * 1.28)) * 1024
            clock = getattr(p, "memory_clock_rate", 0) or 0
            bus = getattr(p, "memory_bus_width", 0) or 0
            mem = 2 * clock * 1e3 * bus / 8 / 1e9  # DDR: two transfers a clock
            return _GpuInfo(
                p.name,
                cc,
                p.multi_processor_count,
                p.L2_cache_size,
                p.shared_memory_per_multiprocessor,
                p.shared_memory_per_block_optin,
                l1,
                round(mem, 1),
            )

        _tuning.gpu_info = _gpu_info
        print("[wincompat] patched tuning.gpu_info (no memory_clock_rate on this torch)", flush=True)
    else:
        print("[wincompat] memory_clock_rate available, tuning patch not needed", flush=True)
except Exception as exc:  # pragma: no cover
    print(f"[wincompat] tuning patch skipped: {exc}", flush=True)
