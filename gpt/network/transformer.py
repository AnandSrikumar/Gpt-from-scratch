import torch
import torch.nn as nn
from gpt.network.multiheaded_attn import MultiHeadedAttention
from gpt.network.ffn import FeedForward


class TransformerBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads, context_length):
        super().__init__()

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.attention = MultiHeadedAttention(
            embedding_dim,
            num_heads,
            context_length
        )

        self.ff = FeedForward(embedding_dim)

    def forward(self, x):

        # 1. Attention block
        shortcut = x

        x = self.norm1(x)
        x = self.attention(x)

        x = x + shortcut

        # 2. Feed-forward block
        shortcut = x

        x = self.norm2(x)
        x = self.ff(x)

        x = x + shortcut

        return x