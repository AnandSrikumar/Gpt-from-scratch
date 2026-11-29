import torch
import torch.nn as nn

class EmbeddingLayer(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, context_length: int):
        super().__init__()
        self.token_embeds = nn.Embedding(vocab_size, embedding_dim)
        self.position_embeds = nn.Embedding(context_length, embedding_dim)

    def forward(self, token_ids):
        _, seq_len = token_ids.shape
        tok = self.token_embeds(token_ids)

        positions = torch.arange(
            seq_len,
            device=token_ids.device
        )

        pos = self.position_embeds(positions)
        x = tok + pos
        return x