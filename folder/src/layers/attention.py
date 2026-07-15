import itertools
import math

import torch
import torch.nn.functional as F
from torch import nn

from .rope import RotaryEmbedding, apply_rotary_pos_emb


class ModernMultiHeadAttention(nn.Module):
    """Multi-head attention with RoPE and PyTorch SDPA when available."""

    NEW_ID = itertools.count()

    def __init__(self, n_heads: int, dim: int, src_dim: int, dropout: float = 0.0,
                 use_rope: bool = True, rope_base: float = 10000.0, xav_init: bool = False):
        super().__init__()
        self.layer_id = next(ModernMultiHeadAttention.NEW_ID)
        self.dim = dim
        self.src_dim = src_dim
        self.n_heads = n_heads
        self.dropout = dropout
        self.use_rope = use_rope and src_dim == dim
        if dim % n_heads != 0:
            raise ValueError("transformer dim must be a multiple of n_heads")
        self.head_dim = dim // n_heads

        self.q_lin = nn.Linear(dim, dim)
        self.k_lin = nn.Linear(src_dim, dim)
        self.v_lin = nn.Linear(src_dim, dim)
        self.out_lin = nn.Linear(dim, dim)
        self.rope = RotaryEmbedding(self.head_dim, base=rope_base) if self.use_rope else None

        if xav_init:
            gain = (1 / math.sqrt(2)) if self.src_dim == self.dim else 1.0
            nn.init.xavier_uniform_(self.q_lin.weight, gain=gain)
            nn.init.xavier_uniform_(self.k_lin.weight, gain=gain)
            nn.init.xavier_uniform_(self.v_lin.weight, gain=gain)
            nn.init.xavier_uniform_(self.out_lin.weight)
            nn.init.constant_(self.out_lin.bias, 0.0)

    def _shape(self, x: torch.Tensor, bs: int) -> torch.Tensor:
        return x.view(bs, -1, self.n_heads, self.head_dim).transpose(1, 2)

    def _unshape(self, x: torch.Tensor, bs: int) -> torch.Tensor:
        return x.transpose(1, 2).contiguous().view(bs, -1, self.dim)

    def forward(self, input, mask, kv=None, use_cache=False, cache=None, first_loop=True):
        bs, qlen, dim = input.size()
        if dim != self.dim:
            raise ValueError(f"Dimensions do not match: {dim} input vs {self.dim} configured")

        if kv is None:
            klen = qlen if not use_cache else cache["slen"] + qlen
        else:
            klen = kv.size(1)

        q = self._shape(self.q_lin(input), bs)
        if kv is None:
            k = self._shape(self.k_lin(input), bs)
            v = self._shape(self.v_lin(input), bs)
            if self.rope is not None:
                offset = cache["slen"] if use_cache else 0
                cos, sin = self.rope(qlen, device=input.device, dtype=q.dtype, offset=offset)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
        elif not use_cache or self.layer_id not in cache:
            k = self._shape(self.k_lin(kv), bs)
            v = self._shape(self.v_lin(kv), bs)

        if use_cache:
            if self.layer_id in cache:
                if kv is None and first_loop:
                    k_prev, v_prev = cache[self.layer_id]
                    k = torch.cat([k_prev, k], dim=2)
                    v = torch.cat([v_prev, v], dim=2)
                else:
                    k, v = cache[self.layer_id]
            cache[self.layer_id] = (k, v)

        if mask.dim() == 3:
            keep_mask = mask[:, None, :, :klen]
        else:
            keep_mask = mask[:, None, None, :klen]
        keep_mask = keep_mask.to(torch.bool)

        if hasattr(F, "scaled_dot_product_attention"):
            context = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=keep_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )
        else:
            scores = torch.matmul(q / math.sqrt(self.head_dim), k.transpose(2, 3))
            scores = scores.masked_fill(~keep_mask.expand_as(scores), -float("inf"))
            weights = F.softmax(scores.float(), dim=-1).type_as(scores)
            weights = F.dropout(weights, p=self.dropout, training=self.training)
            context = torch.matmul(weights, v)

        return self.out_lin(self._unshape(context, bs))
