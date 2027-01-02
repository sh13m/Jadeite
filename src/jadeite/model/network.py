"""Field-attention actor and critic.

This follows the Field-Time Transformer (arXiv:2611.35759). Each of the 34 tile
kinds is one field and a global field holds the table state. In the actor, every
block first lets each field look back over its own past in the current hand, then
mixes the fields. Each action is read from the field it belongs to. As in the
paper, the critic has no temporal attention.
"""

from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from jadeite.model.actions import RED_FIVE_KINDS
from jadeite.model.config import ModelConfig
from jadeite.model.features import (
    N_GLOBAL_FEATURES,
    N_HIDDEN_FEATURES,
    N_TILE_FEATURES,
    N_TILES,
)
from jadeite.model.history import History

# The global field reads action ids 37-41 and 76-85. See `jadeite.model.actions`.
GLOBAL_ACTIONS_BEFORE_KAN = 5
GLOBAL_ACTIONS_AFTER_KAN = 10


def rotate(x: Tensor, positions: Tensor) -> Tensor:
    """Apply rotary position embedding. `x` is (n, fields, heads, size)."""
    half = x.shape[-1] // 2
    steps = torch.arange(half, device=x.device, dtype=torch.float32)
    angles = positions[:, None].float() * 10_000.0 ** (-steps / half)
    cos = angles.cos()[:, None, None]
    sin = angles.sin()[:, None, None]
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1).to(x.dtype)


class TemporalAttention(nn.Module):
    """Attention of each field over its own past in the current hand."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the projections."""
        super().__init__()
        inner = config.heads * config.head_size
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, 3 * inner, bias=False)
        self.out = nn.Linear(inner, config.width, bias=False)
        # Starting at zero lets a model without history gain it unchanged.
        nn.init.zeros_(self.out.weight)

    def forward(self, x: Tensor, layer: int, history: History) -> Tensor:
        """Attend over time. `x` is (batch, fields, width)."""
        batch, fields, _ = x.shape
        q, k, v = self.qkv(x).view(batch, fields, 3, self.heads, -1).unbind(2)
        q = rotate(q, history.positions)
        k = rotate(k, history.positions)
        out: Tensor = self.out(history.attend(layer, q, k, v).flatten(2))
        return out


class FieldAttention(nn.Module):
    """Multi-head self-attention across the fields of one decision."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the projections."""
        super().__init__()
        inner = config.heads * config.head_size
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
    """Pre-norm temporal attention, field attention and feed-forward network."""

    def __init__(self, config: ModelConfig, layer: int) -> None:
        """Create the sub-layers."""
        super().__init__()
        self.layer = layer
        self.temporal: TemporalAttention | None = None
        if config.history:
            self.temporal_norm = nn.RMSNorm(config.width)
            self.temporal = TemporalAttention(config)
        self.attention_norm = nn.RMSNorm(config.width)
        self.attention = FieldAttention(config)
        self.ffn_norm = nn.RMSNorm(config.width)
        self.ffn = SwiGLU(config.width)

    def forward(self, x: Tensor, history: History | None) -> Tensor:
        """Apply the residual sub-layers."""
        if self.temporal is not None:
            if history is None:
                raise ValueError("this model needs a history")
            x = x + self.temporal(self.temporal_norm(x), self.layer, history)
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
        self.blocks = nn.ModuleList(
            Block(config, layer) for layer in range(config.layers)
        )
        self.norm = nn.RMSNorm(config.width)
        for embedding in (self.suit_embedding, self.rank_embedding):
            nn.init.normal_(embedding.weight, std=0.02)

    def forward(
        self,
        tiles: Tensor,
        table: Tensor,
        history: History | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return tile fields (batch, 34, width) and the global field."""
        identity = self.suit_embedding(self.suits) + self.rank_embedding(self.ranks)
        x = torch.cat(
            (self.tile_input(tiles) + identity, self.global_input(table)[:, None]),
            dim=1,
        )
        for block in self.blocks:
            x = block(x, history)
        out: Tensor = self.norm(x)
        return out[:, :N_TILES], out[:, N_TILES]


class Actor(nn.Module):
    """Policy over `jadeite.model.actions`, from public information only."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the encoder and the per-field readouts."""
        super().__init__()
        self.config = config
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

    def forward(
        self,
        tiles: Tensor,
        table: Tensor,
        mask: Tensor,
        history: History | None = None,
    ) -> Tensor:
        """Return log-probabilities, with illegal actions at a huge negative value."""
        tile_fields, global_field = self.encoder(tiles, table, history)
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
        self.encoder = FieldEncoder(
            replace(config, history=0),
            N_TILE_FEATURES + N_HIDDEN_FEATURES,
        )
        self.head = nn.Linear(config.width, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tiles: Tensor, table: Tensor, hidden: Tensor) -> Tensor:
        """Return one value per decision."""
        _, global_field = self.encoder(torch.cat((tiles, hidden), dim=-1), table)
        value: Tensor = self.head(global_field)
        return value.squeeze(-1).float()
