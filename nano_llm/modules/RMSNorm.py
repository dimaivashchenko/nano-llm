# Root Mean Square Layer Normalization 
import torch
import torch.nn as nn

class RMSNorm(nn.Module):

    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        self.d_model = d_model
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        RMS = torch.sqrt((x**2).mean(dim = -1, keepdim= True) + self.eps)

        result = self.g * (x) / RMS
        # Return the result in the original dtype
        return result.to(in_dtype)
