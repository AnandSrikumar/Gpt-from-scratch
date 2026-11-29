import torch
import torch.nn as nn

from gpt.network.embedding import EmbeddingLayer
from gpt.network.transformer import TransformerBlock


class GPTModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        context_length,
        num_heads,
        num_layers
    ):
        super().__init__()

        self.embedding = EmbeddingLayer(
            vocab_size,
            embedding_dim,
            context_length
        )

        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim,
                num_heads,
                context_length
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(embedding_dim)

        self.output_layer = nn.Linear(
            embedding_dim,
            vocab_size,
            bias=False
        )

    def forward(self, x):
        x = self.embedding(x)
        for block in self.transformer_blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = self.output_layer(x)
        return logits