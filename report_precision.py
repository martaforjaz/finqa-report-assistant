"""Experimental FP8/INT8 feed-forward layers for the local PyTorch CUDA benchmark."""

from report_generate import torch


def _pack(x, kind):
    if kind == "fp8":
        # Tensor-wide positive scales for cuBLASLt. Clamp before the E4M3FN conversion.
        scale = x.abs().amax().float().clamp_min(1e-8) / 448
        packed = (x.float() / scale).clamp_(-448, 448).to(torch.float8_e4m3fn)
    elif kind == "int8":
        # Rows are tokens for activations and output channels for weights.
        scale = x.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) / 127
        packed = (x.float() / scale).round_().clamp_(-127, 127).to(torch.int8)
    else:
        raise ValueError(kind)
    return packed, scale


class EightBitLinear(torch.nn.Module):
    """No dequantized weight copy. Only use with merged, bias-free inference layers."""

    def __init__(self, linear, kind):
        super().__init__()
        if linear.bias is not None or not linear.weight.is_cuda:
            raise ValueError("Expected a bias-free CUDA linear layer")
        self.kind = kind
        weight, scale = _pack(linear.weight.detach(), kind)
        self.register_buffer("packed", weight.t())
        self.register_buffer("scale", scale if kind == "fp8" else scale.t())

    def forward(self, x):
        matrix = x.reshape(-1, x.shape[-1]).contiguous()
        if matrix.shape[0] % 16:
            raise ValueError("Use a captured batch size divisible by 16")
        a, scale = _pack(matrix, self.kind)
        if self.kind == "fp8":
            out = torch._scaled_mm(a, self.packed, scale, self.scale, out_dtype=x.dtype)
        else:
            accum = torch._int_mm(a, self.packed)
            out = (accum.float() * scale * self.scale).to(x.dtype)
        return out.reshape(*x.shape[:-1], self.packed.shape[1])


@torch.inference_mode()
def convert(model, kind):
    changed = 0
    for block in model.model.layers:
        for name in ("gate_proj", "up_proj", "down_proj"):
            layer = getattr(block.mlp, name)
            changed += layer.weight.numel()
            setattr(block.mlp, name, EightBitLinear(layer, kind))
    torch.cuda.empty_cache()
    return changed
