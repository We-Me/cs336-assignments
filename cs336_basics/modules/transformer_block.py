from torch import nn
import torch

from cs336_basics.modules import RMSNorm, CausalMultiHeadSelfAttention, PositionWiseFFN


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_heads: int,
        max_seq_len: int | None = None,
        theta: float |None = None,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super(TransformerBlock, self).__init__()
        self.norm1 = RMSNorm(
            d_model=d_model,
            eps=eps,
            device=device,
            dtype=dtype
        )
        self.attn = CausalMultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            theta=theta,
            device=device,
            dtype=dtype
        )
        self.norm2 = RMSNorm(
            d_model=d_model,
            eps=eps,
            device=device,
            dtype=dtype
        )
        self.ffn = PositionWiseFFN(
            d_model=d_model,
            d_ff=d_ff,
            device=device,
            dtype=dtype
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        _, s, _ = x.shape
        token_positions = torch.arange(0, s, step=1, device=x.device, dtype=torch.int)

        x = x + self.attn(self.norm1(x), token_positions, attn_mask)
        return x + self.ffn(self.norm2(x))
