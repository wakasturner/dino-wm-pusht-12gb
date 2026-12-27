"""Opt-in, process-local replacement of upstream models.vit.Attention.forward with
torch's fused scaled_dot_product_attention. Same math as upstream (same q/k/v/out
projections, same 1/sqrt(dim_head) scale, same frame-causal mask, dropout on the attention
probabilities in train mode); it just never materializes the (b, heads, 588, 588) score
tensors. Weights are unchanged, and checkpoints still pickle upstream's Attention class,
so plan.py evaluates them with the original implementation. Equivalence is tested by
scripts/test_fast_attention.py. Adapted from upstream models/vit.py (MIT, LICENSE.dino_wm).
"""
import torch.nn.functional as F
from einops import rearrange

from harness import paths  # noqa: F401

_ORIG = None


def _sdpa_forward(self, x):
    B, T, C = x.size()
    x = self.norm(x)
    qkv = self.to_qkv(x).chunk(3, dim=-1)
    q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv)
    keep = self.bias[:, :, :T, :T] != 0  # upstream: masked_fill(bias == 0, -inf)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=keep,
                                         dropout_p=self.dropout.p if self.training else 0.0,
                                         scale=self.scale)
    out = rearrange(out, "b h n d -> b n (h d)")
    return self.to_out(out)


def enable():
    global _ORIG
    import models.vit as vit
    if _ORIG is None:
        _ORIG = vit.Attention.forward
    vit.Attention.forward = _sdpa_forward


def disable():
    import models.vit as vit
    if _ORIG is not None:
        vit.Attention.forward = _ORIG
