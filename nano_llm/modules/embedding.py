import torch
import torch.nn as nn

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device: torch.device | str | None = None, dtype: torch.dtype |  str | None = None):
        super().__init__()
        if device and isinstance(device, str):
            device = torch.device(device)

        if dtype and isinstance(dtype, str):
            resolved_dtype = dtype.removeprefix("torch.")
            dtype = getattr(torch, resolved_dtype, None)
            if not isinstance(dtype, torch.dtype):
                raise ValueError(f"Unsupported torch dtype: {dtype!r}")
            dtype = resolved_dtype


        self.embedding  = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        torch.nn.init.trunc_normal_(self.embedding, mean = 0, std = 1, a = -3,b = 3)


    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding[token_ids]
