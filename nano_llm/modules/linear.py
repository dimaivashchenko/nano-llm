import torch
import torch.nn as nn

class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device: torch.device | None = None, dtype: torch.dtype |  None = None):
        super().__init__()
        self.W = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        m = 0
        sigma =  (2 / (in_features + out_features)) ** 0.5
        a = - 3 * sigma
        b = 3 * sigma
        torch.nn.init.trunc_normal_(self.W, mean=m, std=sigma, a=a, b=b)

    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("...d,od -> ...o", x, self.W) 

