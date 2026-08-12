import torch

from cs336_basics.optim import SGD


def example(lr: float, t: int = 10):
    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = SGD([weights], lr=lr)

    for _ in range(t):
        opt.zero_grad() # Reset the gradients for all learnable parameters.
        loss = (weights**2).mean() # Compute a scalar loss value.
        print(loss.cpu().item())
        loss.backward() # Run backward pass, which computes gradients.
        opt.step() # Run optimizer step.


if __name__ == "__main__":
    torch.manual_seed(42)

    for lr in [1.0, 1e1, 1e2, 1e3]:
        print(f"===== lr={lr} =====")
        example(lr, t=10)
        print(f"===================")
