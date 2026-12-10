"""Memory-efficient stream mixing for mHC; CUDA compilation uses no CUDA Graphs."""
import torch
import torch.nn.functional as F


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


def _square_sum(x):
    return x.float().square().sum(-1, keepdim=True)


_square_sum_cuda = torch.compile(_square_sum, fullgraph=True, options={'triton.cudagraphs': False})


def _normalize(x, scale):
    return x.float() * scale


_normalize_cuda = torch.compile(_normalize, fullgraph=True, options={'triton.cudagraphs': False})


def project(residual, weight, eps):
    streams, hidden = residual.shape[-2:]
    squared_sum = None
    for i in range(streams):
        chunk = residual[..., i, :]
        square = (_square_sum_cuda if residual.is_cuda else _square_sum)(chunk)
        squared_sum = square if squared_sum is None else squared_sum + square
    scale = torch.rsqrt(squared_sum / (streams * hidden) + eps)
    projected = None
    for i in range(streams):
        chunk = residual[..., i, :]
        normalized = (_normalize_cuda if residual.is_cuda else _normalize)(chunk, scale)
        part = F.linear(normalized, weight[:, i * hidden:(i + 1) * hidden].float())
        projected = part if projected is None else projected + part
    return projected


def _project_fullgraph(residual, weight, eps):
    streams, hidden = residual.shape[-2:]
    squared_sum = None
    for i in range(streams):
        square = _square_sum(residual[..., i, :])
        squared_sum = square if squared_sum is None else squared_sum + square
    scale = torch.rsqrt(squared_sum / (streams * hidden) + eps)
    projected = None
    for i in range(streams):
        normalized = _normalize(residual[..., i, :], scale)
        part = F.linear(normalized, weight[:, i * hidden:(i + 1) * hidden].float())
        projected = part if projected is None else projected + part
    return projected


_project_fullgraph_cuda = torch.compile(_project_fullgraph, fullgraph=True,
                                        options={'triton.cudagraphs': False})


def project_compiled(residual, weight, eps):
    return (_project_fullgraph_cuda if residual.is_cuda else _project_fullgraph)(residual, weight, eps)


def project_bf16(residual, weight, eps):
    flat = residual.flatten(-2)
    squared_sum = (_square_sum_cuda if flat.is_cuda else _square_sum)(flat)
    scale = torch.rsqrt(squared_sum / flat.shape[-1] + eps)
    return F.linear(flat, weight.to(flat.dtype)).float() * scale
