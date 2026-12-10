"""Launch e053 CuTe kernels through TVM-FFI when the runtime provides it."""

from ctypes import c_void_p
from importlib.util import find_spec
from threading import Lock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import torch

from model.kernel.e047.engram import _launch

_ffi = find_spec("tvm_ffi") is not None
_compiled = {}
_compile_lock = Lock()


def launch(operation, tensors, scalars=(), constants=()):
    if not _ffi:
        _launch(operation, tensors, tuple(map(cutlass.Float32, scalars)), constants)
        return

    device = tensors[0].device
    stream = torch.cuda.current_stream(device).cuda_stream
    key = operation, device, constants, tuple(t.dtype for t in tensors)
    kernel = _compiled.get(key)
    if kernel is None:
        with _compile_lock:
            kernel = _compiled.get(key)
            if kernel is None:
                views = tuple(
                    from_dlpack(tensor.detach(), assumed_align=16 if tensor.ndim == 2 else tensor.element_size(),
                                enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=tensor.ndim - 1)
                    for tensor in tensors
                )
                args = tuple(map(cutlass.Float32, scalars))
                kernel = _compiled[key] = cute.compile(
                    operation, *views, *args, *constants, cuda.CUstream(stream), options="--enable-tvm-ffi",
                )
    detached = (tensor.detach() if tensor.requires_grad else tensor for tensor in tensors)
    kernel(*detached, *scalars, c_void_p(stream))
