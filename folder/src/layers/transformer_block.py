import torch
from torch import nn

from .attention import ModernMultiHeadAttention
from .rmsnorm import RMSNorm
from .swiglu import FeedForward


class ModernTransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block used for the modern SALSA architecture."""

    def __init__(self, params, is_encoder: bool):
        super().__init__()
        self.is_encoder = is_encoder
        self.is_decoder = not is_encoder
        self.dim = params.enc_emb_dim if is_encoder else params.dec_emb_dim
        self.src_dim = params.enc_emb_dim
        self.n_heads = params.n_enc_heads if is_encoder else params.n_dec_heads
        self.hidden_dim = getattr(params, "ffn_hidden_dim", 0) or self.dim * 4
        self.dropout = nn.Dropout(params.dropout)

        self.self_attn_norm = RMSNorm(self.dim, eps=getattr(params, "rms_norm_eps", 1e-6))
        self.self_attention = ModernMultiHeadAttention(
            self.n_heads,
            self.dim,
            self.dim,
            dropout=params.attention_dropout,
            use_rope=getattr(params, "use_rope", True),
            rope_base=getattr(params, "rope_base", 10000.0),
            xav_init=params.xav_init,
        )
        if self.is_decoder:
            self.cross_attn_norm = RMSNorm(self.dim, eps=getattr(params, "rms_norm_eps", 1e-6))
            self.cross_attention = ModernMultiHeadAttention(
                self.n_heads,
                self.dim,
                self.src_dim,
                dropout=params.attention_dropout,
                use_rope=False,
                xav_init=params.xav_init,
            )
        self.ffn_norm = RMSNorm(self.dim, eps=getattr(params, "rms_norm_eps", 1e-6))
        self.ffn = FeedForward(
            self.dim,
            self.hidden_dim,
            dropout=params.dropout,
            activation=getattr(params, "activation", "swiglu"),
        )

    def forward(self, x, attn_mask, src_mask=None, src_enc=None, use_cache=False, cache=None):
        # Pre-norm keeps the residual branch unnormalized, matching modern LLM blocks.
        attn = self.self_attention(self.self_attn_norm(x), attn_mask, use_cache=use_cache, cache=cache)
        x = x + self.dropout(attn)
        if self.is_decoder and src_enc is not None:
            attn = self.cross_attention(self.cross_attn_norm(x), src_mask, kv=src_enc, use_cache=use_cache, cache=cache)
            x = x + self.dropout(attn)
        x = x + self.ffn(self.ffn_norm(x))
        return x
