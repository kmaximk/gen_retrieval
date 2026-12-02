from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F


class SemanticDecoder(nn.Module):
    def __init__(
        self, input_dim: int, code_sizes: Sequence[int], hidden: int
    ) -> None:
        super().__init__()
        self.condition = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.Tanh()
        )
        self.heads = nn.ModuleList(
            nn.Linear(hidden, size) for size in code_sizes
        )
        self.tokens = nn.ModuleList(
            nn.Embedding(size, hidden) for size in code_sizes[:-1]
        )
        self.recurrent = nn.GRUCell(hidden, hidden)

    def advance(self, level: int, tokens: Tensor, state: Tensor) -> Tensor:
        embedded = self.tokens[level](tokens).flatten(0, -2)
        return self.recurrent(embedded, state.flatten(0, -2)).reshape_as(state)

    def forward(self, query: Tensor, codes: Tensor) -> list[Tensor]:
        state = self.condition(query)
        logits = []
        for level, head in enumerate(self.heads):
            logits.append(head(state))
            if level < len(self.tokens):
                state = self.advance(level, codes[:, level], state)
        return logits


@dataclass(frozen=True, slots=True)
class PrefixIndex:
    transitions: tuple[Tensor, ...]

    @classmethod
    def from_codes(
        cls,
        codes: NDArray[np.int64],
        code_sizes: Sequence[int],
        *,
        device: str = "cpu",
    ) -> "PrefixIndex":
        if (
            codes.ndim != 2
            or not all(codes.shape)
            or codes.shape[1] != len(code_sizes)
        ):
            raise ValueError(
                "Codes must be a non-empty matrix with one column per \
                    vocabulary."
            )
        parent = np.zeros(len(codes), dtype=np.int64)
        parent_count = 1
        tables = []
        for level, size in enumerate(code_sizes):
            tokens = codes[:, level]
            if tokens.min() < 0 or tokens.max() >= size:
                raise ValueError(
                    "Semantic ID token is outside its vocabulary."
                )
            prefixes = np.column_stack((parent, tokens))
            unique, child = np.unique(prefixes, axis=0, return_inverse=True)
            if level == len(code_sizes) - 1:
                if len(unique) != len(codes):
                    raise ValueError("Semantic IDs must be unique.")
                child = np.arange(len(codes), dtype=np.int64)
            table = np.full((parent_count, size), -1, dtype=np.int64)
            table[parent, tokens] = child
            tables.append(torch.as_tensor(table, device=device))
            parent, parent_count = child, len(unique)
        return cls(tuple(tables))


@torch.inference_mode()
def generate_rows(
    model: SemanticDecoder,
    query: Tensor,
    index: PrefixIndex,
    *,
    k: int,
    beam: int,
) -> list[list[int]]:
    if not 1 <= k <= beam:
        raise ValueError("Require 1 <= k <= beam.")
    state = model.condition(query).unsqueeze(1)
    nodes = torch.zeros((len(query), 1), dtype=torch.long, device=query.device)
    scores = query.new_zeros((len(query), 1))
    batches = torch.arange(len(query), device=query.device)[:, None]
    for level, (head, table) in enumerate(
        zip(model.heads, index.transitions, strict=True)
    ):
        next_nodes = table[nodes.clamp_min(0)]
        logits = F.log_softmax(head(state), dim=-1)
        options = (scores.unsqueeze(-1) + logits).masked_fill(
            next_nodes < 0, -torch.inf
        )
        flat = options.flatten(start_dim=1)
        scores, picks = flat.topk(min(beam, flat.shape[1]), dim=1)
        vocab = table.shape[1]
        parents, tokens = picks // vocab, picks % vocab
        nodes = next_nodes[batches, parents, tokens]
        if level < len(model.tokens):
            state = model.advance(level, tokens, state[batches, parents])

    rows = nodes[:, :k].masked_fill(~scores[:, :k].isfinite(), -1).tolist()
    return [[row for row in ranking if row >= 0] for ranking in rows]
