from __future__ import annotations

import json
import logging
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class BasicsTransformerLM(nn.Module):
    """A small decoder-only Transformer LM for scaling-law experiments."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        attn_pdrop: Optional[float] = None,
        residual_pdrop: Optional[float] = None,
    ):
        self.config = {
            key: value
            for key, value in locals().items()
            if key != "self" and not (key.startswith("__") and key.endswith("__"))
        }
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if context_length <= 0:
            raise ValueError("context_length must be positive")

        self.context_length = context_length
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        self.position_embeddings = nn.Embedding(context_length, d_model)
        self.embedding_dropout = residual_pdrop or 0.0
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    attn_pdrop=attn_pdrop,
                    residual_pdrop=residual_pdrop,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = nn.LayerNorm(d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        logger.info(
            "number of non-embedding parameters: %.2fM", self.get_num_params() / 1e6
        )

    def get_num_params(self, non_embedding: bool = True) -> int:
        n_params = sum(parameter.numel() for parameter in self.parameters())
        if non_embedding:
            n_params -= self.position_embeddings.weight.numel()
            n_params -= self.token_embeddings.weight.numel()
        return n_params

    def forward(self, x: torch.LongTensor) -> torch.FloatTensor:
        if x.ndim != 2:
            raise ValueError("x must have shape (batch, sequence_length)")
        _, sequence_length = x.size()
        if sequence_length > self.context_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds context length {self.context_length}"
            )

        embedded_tokens = self.token_embeddings(x)
        positions = torch.arange(sequence_length, dtype=torch.long, device=x.device).unsqueeze(0)
        embedded_positions = self.position_embeddings(positions)
        x = embedded_tokens + embedded_positions
        x = F.dropout(x, self.embedding_dropout, training=self.training)

        for layer in self.layers:
            x = layer(x)

        x = self.ln_final(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        x: torch.LongTensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        eos_token_id: Optional[int] = None,
    ) -> torch.LongTensor:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() != 2 or x.size(0) != 1:
            raise ValueError("x must have shape (seq_len,) or (1, seq_len)")

        original_sequence_length = x.size(-1)
        for _ in range(max_new_tokens):
            x_cond = x[:, -self.context_length :]
            logits = self.forward(x_cond)
            next_token_logits = logits[:, -1] / temperature
            if top_k is not None:
                top_k = min(top_k, next_token_logits.size(-1))
                topk_values, _ = torch.topk(next_token_logits, top_k)
                threshold = topk_values[:, -1].unsqueeze(-1)
                next_token_logits = next_token_logits.masked_fill(
                    next_token_logits < threshold, float("-inf")
                )
            next_token_probabilities = F.softmax(next_token_logits, dim=-1)
            next_token_id = torch.multinomial(next_token_probabilities, num_samples=1)
            x = torch.cat((x, next_token_id), dim=-1)
            if eos_token_id is not None and next_token_id.item() == eos_token_id:
                break
        return x[:, original_sequence_length:]

    @classmethod
    def from_pretrained(cls, pretrained_model_path: str, map_location: str | torch.device = "cpu"):
        config_path = os.path.join(pretrained_model_path, "model_config.json")
        with open(config_path, encoding="utf-8") as config_file:
            config = json.load(config_file)
        model = cls(**config)
        weights_path = os.path.join(pretrained_model_path, "model.pt")
        state_dict = torch.load(weights_path, map_location=map_location)

        unwanted_prefix = "_orig_mod."
        for key in list(state_dict):
            if key.startswith(unwanted_prefix):
                state_dict[key[len(unwanted_prefix) :]] = state_dict.pop(key)
        model.load_state_dict(state_dict)
        return model


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        attn_pdrop: Optional[float] = None,
        residual_pdrop: Optional[float] = None,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=attn_pdrop if attn_pdrop else 0.0,
            bias=False,
            add_bias_kv=False,
            add_zero_attn=False,
            batch_first=True,
        )
        self.ln1 = nn.LayerNorm(d_model, bias=False)
        self.ffn = FFN(d_model=d_model, d_ff=d_ff)
        self.ln2 = nn.LayerNorm(d_model, bias=False)
        self.residual_pdrop = residual_pdrop or 0.0

    def forward(self, x: torch.FloatTensor) -> torch.FloatTensor:
        x_ln = self.ln1(x)
        causal_mask = torch.triu(
            torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        x_attn = self.attn(
            x_ln,
            x_ln,
            x_ln,
            need_weights=False,
            attn_mask=causal_mask,
            is_causal=True,
        )[0]
        x_attn = F.dropout(x_attn, self.residual_pdrop, training=self.training)
        attn_sublayer_output = x + x_attn

        x_ffn = self.ffn(self.ln2(attn_sublayer_output))
        x_ffn = F.dropout(x_ffn, self.residual_pdrop, training=self.training)
        return attn_sublayer_output + x_ffn


class FFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.FloatTensor) -> torch.FloatTensor:
        return self.w2(F.gelu(self.w1(x)))
