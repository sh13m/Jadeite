"""Field-attention actor and critic.

This is the Field-Time Transformer (arXiv:2611.35759) without temporal attention.
Each of the 34 tile kinds is one field and a global field holds the table state.
Attention mixes the fields, and each action is read from the field it belongs to.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from jadeite.model.actions import RED_FIVE_KINDS
from jadeite.model.features import (
    N_GLOBAL_FEATURES,
    N_HIDDEN_FEATURES,
    N_TILE_FEATURES,
    N_TILES,
)

# The global field reads action ids 37-41 and 76-85. See `jadeite.model.actions`.
GLOBAL_ACTIONS_BEFORE_KAN = 5
GLOBAL_ACTIONS_AFTER_KAN = 10


@dataclass(frozen=True)
class ModelConfig:
    """Network size."""

    width: int = 192
    layers: int = 4
    heads: int = 4

    def __post_init__(self) -> None:
        """Reject widths that do not split evenly into attention heads."""
        if self.width % 3 or (2 * self.width // 3) % self.heads:
            raise ValueError("2/3 of width must be a whole multiple of heads")


class FieldAttention(nn.Module):
    """Multi-head self-attention across the fields of one decision."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the projections."""
        super().__init__()
        inner = 2 * config.width // 3
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, 3 * inner, bias=False)
        self.out = nn.Linear(inner, config.width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Attend over fields. `x` is (batch, fields, width)."""
        batch, fields, _ = x.shape
        qkv = self.qkv(x).view(batch, fields, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        mixed = F.scaled_dot_product_attention(q, k, v)
        out: Tensor = self.out(mixed.transpose(1, 2).reshape(batch, fields, -1))
        return out


class SwiGLU(nn.Module):
    """Gated feed-forward network applied to each field separately."""

    def __init__(self, width: int) -> None:
        """Create the projections."""
        super().__init__()
        self.up = nn.Linear(width, 4 * width, bias=False)
        self.down = nn.Linear(2 * width, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the gated projection."""
        value, gate = self.up(x).chunk(2, dim=-1)
        out: Tensor = self.down(value * F.silu(gate))
        return out


class Block(nn.Module):
    """Pre-norm field attention followed by a feed-forward network."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the sub-layers."""
        super().__init__()
        self.attention_norm = nn.RMSNorm(config.width)
        self.attention = FieldAttention(config)
        self.ffn_norm = nn.RMSNorm(config.width)
        self.ffn = SwiGLU(config.width)

    def forward(self, x: Tensor) -> Tensor:
        """Apply both residual sub-layers."""
        mixed: Tensor = x + self.attention(self.attention_norm(x))
        out: Tensor = mixed + self.ffn(self.ffn_norm(mixed))
        return out


class FieldEncoder(nn.Module):
    """Embed the fields and mix them with a stack of blocks."""

    suits: Tensor
    ranks: Tensor

    def __init__(self, config: ModelConfig, tile_features: int) -> None:
        """Create the embeddings and blocks."""
        super().__init__()
        self.tile_input = nn.Linear(tile_features, config.width)
        self.global_input = nn.Linear(N_GLOBAL_FEATURES, config.width)
        # Suit and rank are shared, so 3m and 3p start out related. Honors use
        # their own ranks because they do not form sequences.
        self.suit_embedding = nn.Embedding(4, config.width)
        self.rank_embedding = nn.Embedding(9 + 7, config.width)
        kinds = torch.arange(N_TILES)
        self.register_buffer("suits", kinds // 9, persistent=False)
        self.register_buffer(
            "ranks",
            torch.where(kinds < 27, kinds % 9, kinds - 27 + 9),
            persistent=False,
        )
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.RMSNorm(config.width)
        for embedding in (self.suit_embedding, self.rank_embedding):
            nn.init.normal_(embedding.weight, std=0.02)

    def forward(self, tiles: Tensor, table: Tensor) -> tuple[Tensor, Tensor]:
        """Return tile fields (batch, 34, width) and the global field."""
        identity = self.suit_embedding(self.suits) + self.rank_embedding(self.ranks)
        x = torch.cat(
            (self.tile_input(tiles) + identity, self.global_input(table)[:, None]),
            dim=1,
        )
        for block in self.blocks:
            x = block(x)
        out: Tensor = self.norm(x)
        return out[:, :N_TILES], out[:, N_TILES]


class Actor(nn.Module):
    """Policy over `jadeite.model.actions`, from public information only."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the encoder and the per-field readouts."""
        super().__init__()
        self.encoder = FieldEncoder(config, N_TILE_FEATURES)
        self.tile_head = nn.Linear(config.width, 3)  # discard, kan, red discard
        self.global_head = nn.Linear(
            config.width,
            GLOBAL_ACTIONS_BEFORE_KAN + GLOBAL_ACTIONS_AFTER_KAN,
        )
        # Start close to uniform over legal actions.
        for head in (self.tile_head, self.global_head):
            nn.init.normal_(head.weight, std=0.01 / config.width**0.5)
            nn.init.zeros_(head.bias)

    def forward(self, tiles: Tensor, table: Tensor, mask: Tensor) -> Tensor:
        """Return log-probabilities, with illegal actions at a huge negative value."""
        tile_fields, global_field = self.encoder(tiles, table)
        discard, kan, red = self.tile_head(tile_fields).unbind(-1)
        red_discard = red[:, RED_FIVE_KINDS]
        before, after = self.global_head(global_field).split(
            (GLOBAL_ACTIONS_BEFORE_KAN, GLOBAL_ACTIONS_AFTER_KAN),
            dim=-1,
        )
        logits = torch.cat((discard, red_discard, before, kan, after), dim=-1).float()
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        return logits.log_softmax(dim=-1)


class Critic(nn.Module):
    """Expected return of the acting player, given all four hands."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the encoder and the value readout."""
        super().__init__()
        self.encoder = FieldEncoder(config, N_TILE_FEATURES + N_HIDDEN_FEATURES)
        self.head = nn.Linear(config.width, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tiles: Tensor, table: Tensor, hidden: Tensor) -> Tensor:
        """Return one value per decision."""
        _, global_field = self.encoder(torch.cat((tiles, hidden), dim=-1), table)
        value: Tensor = self.head(global_field)
        return value.squeeze(-1).float()
