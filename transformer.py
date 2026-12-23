"""Encoder-decoder Transformer ("Attention Is All You Need", Vaswani et al., 2017).

Every component is built explicitly from basic ``torch.nn`` primitives
(``nn.Embedding``, ``nn.Linear``, ``nn.LayerNorm``, ``nn.Dropout``); none of
PyTorch's prebuilt full-transformer modules are used.

Mask convention used throughout this module: a mask is a boolean tensor that
broadcasts to ``(batch, num_heads, query_len, key_len)``, where ``True`` means
"this query may attend to this key" and ``False`` means "blocked".
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn

__all__ = [
    "causal_mask",
    "padding_mask",
    "PositionalEncoding",
    "MultiHeadAttention",
    "PositionwiseFeedForward",
    "EncoderLayer",
    "DecoderLayer",
    "Encoder",
    "Decoder",
    "Transformer",
]


# --------------------------------------------------------------------------- #
# Mask helpers
# --------------------------------------------------------------------------- #
def causal_mask(size: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Return a ``(1, 1, size, size)`` boolean mask that lets position ``i``
    attend only to positions ``<= i`` (lower-triangular, ``True`` = allowed)."""
    mask = torch.tril(torch.ones(size, size, dtype=torch.bool, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


def padding_mask(tokens: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """Return a ``(batch, 1, 1, seq_len)`` boolean mask that is ``False`` at
    padding positions of ``tokens`` (shape ``(batch, seq_len)``)."""
    return (tokens != pad_idx).unsqueeze(1).unsqueeze(2)


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding added to the input embeddings.

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        # Buffer: moves with the module across devices but is not a parameter.
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(batch, seq_len, d_model)``."""
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_len {self.pe.size(1)} "
                "of the positional encoding."
            )
        return self.dropout(x + self.pe[:, :seq_len])


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention.

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V, computed in parallel over
    ``num_heads`` heads and recombined by an output projection.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, len, d_model) -> (batch, heads, len, d_k)
        batch, length, _ = x.shape
        return x.view(batch, length, self.num_heads, self.d_k).transpose(1, 2)

    @staticmethod
    def scaled_dot_product_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        dropout: Optional[nn.Module] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``q``: ``(..., Lq, d_k)``, ``k``/``v``: ``(..., Lk, d_k)``.

        Returns the attended values ``(..., Lq, d_k)`` and the attention
        weights ``(..., Lq, Lk)``.
        """
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        if dropout is not None:
            attn = dropout(attn)
        return torch.matmul(attn, v), attn

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``query``: ``(batch, Lq, d_model)``; ``key``/``value``:
        ``(batch, Lk, d_model)``; ``mask``: boolean, broadcastable to
        ``(batch, heads, Lq, Lk)``. Returns ``(batch, Lq, d_model)``."""
        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))

        out, _ = self.scaled_dot_product_attention(q, k, v, mask, self.dropout)

        batch, _, q_len, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(batch, q_len, self.d_model)
        return self.w_o(out)


class PositionwiseFeedForward(nn.Module):
    """FFN(x) = max(0, x W1 + b1) W2 + b2, applied to each position independently."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


# --------------------------------------------------------------------------- #
# Encoder / decoder layers
# --------------------------------------------------------------------------- #
class EncoderLayer(nn.Module):
    """Self-attention + feed-forward, each wrapped as
    ``LayerNorm(x + Dropout(sublayer(x)))`` (post-norm, as in the paper)."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.norm1(x + self.dropout1(self.self_attn(x, x, x, src_mask)))
        x = self.norm2(x + self.dropout2(self.feed_forward(x)))
        return x


class DecoderLayer(nn.Module):
    """Masked self-attention, cross-attention over the encoder output
    ("memory"), then feed-forward; each with residual + LayerNorm."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.norm1(x + self.dropout1(self.self_attn(x, x, x, tgt_mask)))
        x = self.norm2(x + self.dropout2(self.cross_attn(x, memory, memory, memory_mask)))
        x = self.norm3(x + self.dropout3(self.feed_forward(x)))
        return x


# --------------------------------------------------------------------------- #
# Stacks
# --------------------------------------------------------------------------- #
class Encoder(nn.Module):
    """Token embedding + positional encoding followed by ``num_layers`` encoder layers."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int,
        dropout: float,
        max_len: int,
        pad_idx: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )

    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``src``: ``(batch, src_len)`` token ids -> ``(batch, src_len, d_model)``."""
        x = self.pos_encoding(self.embedding(src) * math.sqrt(self.d_model))
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class Decoder(nn.Module):
    """Token embedding + positional encoding followed by ``num_layers`` decoder layers."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int,
        dropout: float,
        max_len: int,
        pad_idx: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``tgt``: ``(batch, tgt_len)`` token ids -> ``(batch, tgt_len, d_model)``."""
        x = self.pos_encoding(self.embedding(tgt) * math.sqrt(self.d_model))
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, memory_mask)
        return x


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
class Transformer(nn.Module):
    """Encoder-decoder Transformer that maps source/target token ids to
    target-vocabulary logits.

    Args:
        src_vocab_size: Size of the source vocabulary.
        tgt_vocab_size: Size of the target vocabulary.
        d_model: Model / embedding width.
        num_heads: Number of attention heads (must divide ``d_model``).
        num_encoder_layers: Number of stacked encoder layers.
        num_decoder_layers: Number of stacked decoder layers.
        d_ff: Inner width of the position-wise feed-forward network.
        dropout: Dropout probability used throughout.
        max_len: Maximum supported sequence length for positional encoding.
        pad_idx: Optional padding token id. When given, padding positions in
            ``src`` and ``tgt`` are masked out of attention automatically.
    """

    def __init__(
        self,
        src_vocab_size: int = 10000,
        tgt_vocab_size: int = 10000,
        d_model: int = 512,
        num_heads: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 5000,
        pad_idx: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.encoder = Encoder(
            src_vocab_size, d_model, num_heads, num_encoder_layers, d_ff, dropout, max_len, pad_idx
        )
        self.decoder = Decoder(
            tgt_vocab_size, d_model, num_heads, num_decoder_layers, d_ff, dropout, max_len, pad_idx
        )
        self.generator = nn.Linear(d_model, tgt_vocab_size)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        if self.pad_idx is not None:
            # Keep the padding embedding at zero after re-initialisation.
            with torch.no_grad():
                self.encoder.embedding.weight[self.pad_idx].zero_()
                self.decoder.embedding.weight[self.pad_idx].zero_()

    def make_src_mask(self, src: torch.Tensor) -> Optional[torch.Tensor]:
        """Padding mask for the source, or ``None`` if no ``pad_idx`` is set."""
        if self.pad_idx is None:
            return None
        return padding_mask(src, self.pad_idx)

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        """Causal mask for the target, combined with its padding mask if any."""
        mask = causal_mask(tgt.size(1), device=tgt.device)
        if self.pad_idx is not None:
            mask = mask & padding_mask(tgt, self.pad_idx)
        return mask

    def encode(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.encoder(src, src_mask)

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.decoder(tgt, memory, tgt_mask, memory_mask)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            src: ``(batch, src_len)`` source token ids.
            tgt: ``(batch, tgt_len)`` target token ids (decoder input).
            src_mask: Optional boolean mask broadcastable to
                ``(batch, 1, src_len, src_len)``; defaults to the padding mask
                (or no mask when ``pad_idx`` is ``None``). It is also used to
                mask encoder keys in cross-attention.
            tgt_mask: Optional boolean mask broadcastable to
                ``(batch, 1, tgt_len, tgt_len)``; defaults to the causal mask
                (combined with the padding mask when ``pad_idx`` is set).

        Returns:
            ``(batch, tgt_len, tgt_vocab_size)`` logits.
        """
        if src_mask is None:
            src_mask = self.make_src_mask(src)
        if tgt_mask is None:
            tgt_mask = self.make_tgt_mask(tgt)

        memory = self.encode(src, src_mask)
        out = self.decode(tgt, memory, tgt_mask, src_mask)
        return self.generator(out)
