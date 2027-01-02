import math

import torch
import torch.nn as nn

class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()

        if d_k % 2 != 0:
            raise  ValueError(f"Attention head dimension should be even number for successful RoPE application! Dimension d_k supplied: {d_k}")

        # create sin cos pre-calculated matrices
        self.sin = torch.empty(max_seq_len, d_k // 2, device=device)
        self.cos = torch.empty(max_seq_len, d_k // 2, device=device)

        for token_position in range(max_seq_len):
            for attention_head_pair_position in range(d_k // 2):
                theta_i_k = token_position / (theta ** (2 * attention_head_pair_position / d_k))
                self.sin[token_position][attention_head_pair_position] = math.sin(theta_i_k)
                self.cos[token_position][attention_head_pair_position] = math.cos(theta_i_k)

        self.register_buffer("sin_buffer", self.sin, persistent=False)
        self.register_buffer("cos_buffer", self.cos, persistent=False)
        

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # project sin and cos values for specific token_positions
        even = x[..., 0::2]
        odd = x[..., 1::2]

        sin = self.sin[token_positions]
        cos = self.cos[token_positions]

        result = torch.empty_like(x)
        result[..., 0::2] = even * cos - odd * sin
        result[..., 1::2] = even * sin + odd * cos

        return result
