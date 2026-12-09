"""Memory-efficient stream mixing for mHC; CUDA compilation uses no CUDA Graphs."""
import torch


def _collapse(pre, residual):
    result = pre[..., 0, None] * residual[..., 0, :].float()
    for i in range(1, residual.shape[-2]):
        result = result + pre[..., i, None] * residual[..., i, :].float()
    return result.to(residual.dtype)


def _merge(residual, output, post, mix):
    result = mix[..., 0, :, None] * residual[..., 0, :].float().unsqueeze(-2)
    for i in range(1, residual.shape[-2]):
        result = result + mix[..., i, :, None] * residual[..., i, :].float().unsqueeze(-2)
    result = result + post.unsqueeze(-1) * output.float().unsqueeze(-2)
    return result.to(residual.dtype)


_collapse_cuda = torch.compile(_collapse, fullgraph=True, options={'triton.cudagraphs': False})
_merge_cuda = torch.compile(_merge, fullgraph=True, options={'triton.cudagraphs': False})


def collapse(pre, residual):
    return (_collapse_cuda if residual.is_cuda else _collapse)(pre, residual)


def merge(residual, output, post, mix):
    return (_merge_cuda if residual.is_cuda else _merge)(residual, output, post, mix)
