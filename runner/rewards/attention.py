from typing import Any
import sys
import types
import torch
from torch.nn import functional as F

def _sdpa_memory_efficient_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attn_bias: torch.Tensor | None = None,
    p: float = 0.0,
    scale: float | None = None,
    op: Any = None,
) -> torch.Tensor:
    del op
    return F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attn_bias,
        dropout_p=p,
        scale=scale,
    ).transpose(1, 2)


def install_xformers_sdpa_fallback() -> None:
    try:
        import xformers.ops  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    class _Op:
        pass

    flash = types.SimpleNamespace(FwOp=_Op, BwOp=_Op)
    ops = types.ModuleType("xformers.ops")
    ops.fmha = types.SimpleNamespace(flash=flash, flash3=flash)
    ops.memory_efficient_attention = _sdpa_memory_efficient_attention
    xformers = types.ModuleType("xformers")
    xformers.ops = ops
    sys.modules["xformers"] = xformers
    sys.modules["xformers.ops"] = ops
