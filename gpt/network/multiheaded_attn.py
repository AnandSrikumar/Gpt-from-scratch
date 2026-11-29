import math

import torch.nn as nn
import torch


class MultiHeadedAttention(nn.Module):
    def __init__(self,                 
                 embedding_dim: int,
                 num_heads: int,
                 context_length: int):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(context_length, context_length, dtype=torch.bool),
                diagonal=1
            )
        )

        self.Wq = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, embedding_dim, bias=False)

        self.Wo = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def forward(self, x):
        B, T, E = x.shape
        # 1. Generate queries, keys and values
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)
        # 2. Split into multiple heads
        Q = Q.reshape(B, T, self.num_heads, self.head_dim)
        K = K.reshape(B, T, self.num_heads, self.head_dim)
        V = V.reshape(B, T, self.num_heads, self.head_dim)
        # 3. Move heads before tokens
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        # 4. Calculate scaled attention scores
        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        # 5. Apply precomputed causal mask
        scores = scores.masked_fill(
            self.mask[:T, :T],
            float("-inf")
        )
        # 6. Calculate attention weights
        weights = torch.softmax(scores, dim=-1)
        context = weights @ V

        context = context.transpose(1, 2)
        context = context.reshape(B, T, E)
        return self.Wo(context)