"""Fixed-order accumulation for the image gradients of bilinear sampling operators."""

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode


def _neighbors(y, x, height, width):
    """Four bilinear weights with zero padding and batch-local pixel indices."""
    pixel = torch.arange(len(y), device=y.device).reshape(-1, 1) * height * width
    iy, ix = y.floor().long(), x.floor().long()
    fy, fx = y - iy, x - ix
    for ry, wy in enumerate((1 - fy, fy)):
        for rx, wx in enumerate((1 - fx, fx)):
            yy, xx = iy + ry, ix + rx
            inside = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
            i = pixel + yy.clamp(0, height - 1) * width + xx.clamp(0, width - 1)
            yield i.flatten(), inside, wy, wx, 2 * ry - 1, 2 * rx - 1


def _add(out, index, values, scales):
    # PyTorch uses a deterministic indexed reduction with deterministic algorithms enabled.
    out.index_add_(0, index, values * scales.reshape(-1, 1))


def deform_data_grad(grad, offset, weight):
    """Adjoint of a stride-one, same-padded, ungrouped deformable convolution."""
    b, _, h, w = grad.shape
    _, channels, kh, kw = weight.shape
    k = kh * kw
    y = (
        torch.arange(h, device=grad.device)[:, None]
        + torch.arange(k, device=grad.device)[:, None, None] // kw
        - kh // 2
    )
    x = (
        torch.arange(w, device=grad.device)[None, :]
        + torch.arange(k, device=grad.device)[:, None, None] % kw
        - kw // 2
    )
    y = (y + offset[:, 0::2]).reshape(b, -1)
    x = (x + offset[:, 1::2]).reshape(b, -1)
    cols = weight.flatten(1).T @ grad.transpose(0, 1).reshape(grad.shape[1], -1)
    values = cols.view(channels, k, b, h * w).permute(2, 1, 3, 0).reshape(-1, channels).contiguous()
    out = grad.new_zeros((b * h * w, channels))
    for i, valid, wy, wx, _, _ in _neighbors(y, x, h, w):
        _add(out, i, values, (wy * wx) * valid)
    return out.view(b, h, w, channels).permute(0, 3, 1, 2).contiguous()


class _DeformData(torch.autograd.Function):
    @staticmethod
    def forward(ctx, response, x, offset, weight):
        ctx.save_for_backward(offset, weight)
        return response

    @staticmethod
    def backward(ctx, grad):
        offset, weight = ctx.saved_tensors
        return grad, deform_data_grad(grad, offset, weight), None, None


def convolve(layer, x, offset):
    """Keep the native filter and offset gradients. Accumulate the image adjoint in a fixed order."""
    if x.is_cuda and torch.cuda.current_stream(x.device) != torch.cuda.default_stream(x.device):
        # The graph copy installs a stream-aware sampler on each layer.
        if not getattr(layer, "_stream_safe_sampler", False):
            raise RuntimeError("Run the torchvision 0.15.2 sampler on the default CUDA stream")
    if x.is_cuda and x.requires_grad and torch.is_grad_enabled():
        response = layer(x.detach(), offset)
        return _DeformData.apply(response, x, offset.detach(), layer.weight.detach())
    return layer(x, offset)


class _Grid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, grid):
        ctx.save_for_backward(image, grid)
        return F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    @staticmethod
    def backward(ctx, grad):
        image, grid = ctx.saved_tensors
        b, c, h, w = image.shape
        frame = image.permute(0, 2, 3, 1).reshape(-1, c).float()
        xs, ys = grid.float().reshape(b, -1, 2).unbind(-1)

        # Fused multiply-add preserves CUDA's align_corners=False pixel conversion.
        def pixels(values, extent):
            if values.is_cuda:
                return ((values + 1).double() * (extent / 2) - 0.5).float()
            return ((values + 1) * extent - 1) / 2

        y = pixels(ys, h)
        x = pixels(xs, w)
        values = grad.permute(0, 2, 3, 1).reshape(-1, c).float()
        out = torch.zeros_like(frame)
        gx, gy = torch.zeros_like(x), torch.zeros_like(y)
        for i, valid, wy, wx, sy, sx in _neighbors(y, x, h, w):
            _add(out, i, values, (wy * wx) * valid)
            product = (frame.index_select(0, i) * values).sum(-1).reshape_as(x) * valid
            gx.add_(product * wy, alpha=sx)
            gy.add_(product * wx, alpha=sy)
        dgrid = torch.stack((gx * (w / 2), gy * (h / 2)), -1).view_as(grid)
        return out.reshape(b, h, w, c).permute(0, 3, 1, 2).to(image.dtype), dgrid.to(grid.dtype)


class DecoderSampling(TorchFunctionMode):
    """Scope the RT-DETR change to the native objective. No module-global replacement."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.grid_sample and args[0].is_cuda:
            if (
                len(args) != 2
                or kwargs.get("mode", "bilinear") != "bilinear"
                or kwargs.get("padding_mode", "zeros") != "zeros"
                or kwargs.get("align_corners", None) is not False
            ):
                raise ValueError("Unexpected decoder sampling settings")
            return _Grid.apply(*args)
        return func(*args, **kwargs)
