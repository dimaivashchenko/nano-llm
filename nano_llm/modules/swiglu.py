import torch
import torch.nn as nn
from torch import Tensor

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()

        self.w1 = nn.Parameter(torch.empty(d_ff, d_model))
        self.init_weights(self.w1)

        self.w2 = nn.Parameter(torch.empty(d_model, d_ff))
        self.init_weights(self.w2)

        self.w3 = nn.Parameter(torch.empty(d_ff, d_model))
        self.init_weights(self.w3)

    def init_weights(self, weights: Tensor) -> None:
        dimensions = weights.size()
        mean = 0
        std = (2 / sum(dimensions)) ** 0.5

        a = - 3 * std
        b = 3 * std
        torch.nn.init.trunc_normal_(weights, mean, std, a, b)

    def multiply_matices(self, a: Tensor, b: Tensor) -> Tensor:
        return torch.einsum("...d,od -> ...o", a, b)


    def forward(self, x: Tensor) -> Tensor:
        w1_x = self.multiply_matices(x, self.w1)
        w3_x = self.multiply_matices(x, self.w3)

        silu = w1_x * torch.sigmoid(w1_x)
        glu = silu * w3_x

        return self.multiply_matices(glu, self.w2)
