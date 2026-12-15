import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import T5Model


class Tiger(nn.Module):
    """Два токена SID. Второй зависит от запроса и выбранного первого токена."""

    def __init__(self, backbone: T5Model, valid: np.ndarray):
        super().__init__()
        self.t5 = backbone
        self.register_buffer("valid", torch.as_tensor(valid, dtype=torch.bool), persistent=False)
        self.prefix_count = int(valid.any(axis=1).sum())
        self.bucket_count = int(valid.sum())
        first, second = valid.shape
        width = backbone.config.d_model
        self.start = first
        self.tokens = nn.Embedding(first + 1, width)
        self.first = nn.Linear(width, first)
        self.second = nn.Linear(width, second)

    def first_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.first(hidden).float().masked_fill(~self.valid.any(dim=1), -torch.inf)

    def second_logits(self, hidden: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        return self.second(hidden).float().masked_fill(~self.valid[prefix], -torch.inf)

    def forward(self, query: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        a, b = codes // self.valid.size(1), codes % self.valid.size(1)
        inputs = torch.stack((torch.full_like(a, self.start), a), dim=1)
        hidden = self.t5(
            input_ids=query, attention_mask=query.ne(0),
            decoder_inputs_embeds=self.tokens(inputs), use_cache=False,
        ).last_hidden_state
        return (
            F.cross_entropy(self.first_logits(hidden[:, 0]), a)
            + F.cross_entropy(self.second_logits(hidden[:, 1], a), b)
        )

    @torch.inference_mode()
    def route(self, query: torch.Tensor, top: int, beam: int) -> torch.Tensor:
        if not 1 <= top <= self.bucket_count or beam < top:
            raise ValueError(f"Need top <= {self.bucket_count} occupied buckets and beam >= top.")
        if self.training:
            raise ValueError("Switch the model to eval mode before routing.")
        batch, width = len(query), min(beam, self.prefix_count)
        mask = query.ne(0)
        encoder = self.t5.encoder(input_ids=query, attention_mask=mask).last_hidden_state

        def decode(inputs, states, attention_mask):
            return self.t5.decoder(
                inputs_embeds=self.tokens(inputs), encoder_hidden_states=states,
                encoder_attention_mask=attention_mask, use_cache=False,
            ).last_hidden_state[:, -1]

        start = query.new_full((batch, 1), self.start)
        first = self.first_logits(decode(start, encoder, mask)).log_softmax(dim=1)
        prefixes = first.argsort(dim=1, descending=True, stable=True)[:, :width]
        inputs = torch.stack((start.expand_as(prefixes), prefixes), dim=2).reshape(-1, 2)
        hidden = decode(
            inputs, encoder.repeat_interleave(width, dim=0), mask.repeat_interleave(width, dim=0)
        )
        second = self.second_logits(hidden, prefixes.flatten()).log_softmax(dim=1)
        scores = first.gather(1, prefixes)[:, :, None] + second.view(batch, width, -1)
        best = scores.flatten(1).argsort(dim=1, descending=True, stable=True)[:, :top]
        size = self.valid.size(1)
        return prefixes.gather(1, best // size) * size + best % size
