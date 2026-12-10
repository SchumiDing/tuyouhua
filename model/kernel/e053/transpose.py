"""Expose the shared FP8 transpose to torch.compile in the e053 loss."""

import torch

from model.kernel.e047.transpose import transpose_fp8


@torch.library.custom_op("e053::fp8_transpose", mutates_args=())
def transpose(tensor: torch.Tensor) -> torch.Tensor:
    return transpose_fp8(tensor)


@transpose.register_fake
def _(tensor):
    return tensor.new_empty((tensor.size(1), tensor.size(0)))
