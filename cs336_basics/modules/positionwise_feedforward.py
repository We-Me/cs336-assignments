import torch
from torch import nn

from cs336_basics.modules import Linear


class PositionWiseFFN(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super(PositionWiseFFN, self).__init__()
        self.linear1 = Linear(in_features=d_model, out_features=d_ff, device=device, dtype=dtype)
        self.linear2 = Linear(in_features=d_ff, out_features=d_model, device=device, dtype=dtype)
        self.linear3 = Linear(in_features=d_model, out_features=d_ff, device=device, dtype=dtype)

    def silu(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x) * x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.silu(self.linear1(x))
        x = self.linear3(x)
        return self.linear2(gate * x)
