"""Self-contained Muon optimizer with auxiliary AdamW for non-matrix parameters."""
import torch


def zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the orthogonal polar factor of a 2D gradient via Newton-Schulz."""
    if grad.ndim < 2:
        raise ValueError("Newton-Schulz orthogonalization requires a 2D+ tensor")
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if grad.is_cuda else torch.float32
    x = grad.to(work_dtype)
    transposed = grad.size(-2) > grad.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1.0e-7)
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = x.mT
    return x


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Apply Muon to 2D+ parameters and AdamW to 1D/scalar parameters."""

    def __init__(
        self,
        params,
        *,
        lr: float = 5e-5,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ):
        params = [p for p in params if p.requires_grad]
        muon_params = [p for p in params if p.ndim >= 2]
        aux_params = [p for p in params if p.ndim < 2]
        groups = []
        if muon_params:
            groups.append(dict(params=muon_params, use_muon=True, lr=lr,
                               momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps))
        if aux_params:
            groups.append(dict(params=aux_params, use_muon=False, lr=lr,
                               betas=betas, eps=eps, weight_decay=weight_decay))
        if not groups:
            raise ValueError("MuonWithAuxAdam requires at least one trainable parameter")
        super().__init__(groups, {})

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group["use_muon"]:
                beta = group["momentum"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(grad)
                    buf = state["momentum_buffer"]
                    buf.lerp_(grad, 1.0 - beta)
                    update = grad.lerp(buf, beta)
                    mat = update.reshape(update.size(0), -1) if update.ndim > 2 else update
                    orth = zeropower_via_newtonschulz5(mat, steps=ns_steps)
                    scale = max(1.0, mat.size(-2) / mat.size(-1)) ** 0.5
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth.reshape_as(p).to(p.dtype), alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                    exp_avg.lerp_(grad, 1.0 - beta1)
                    exp_avg_sq.lerp_(grad.square(), 1.0 - beta2)
                    bias1 = 1.0 - beta1 ** state["step"]
                    bias2 = 1.0 - beta2 ** state["step"]
                    denom = (exp_avg_sq / bias2).sqrt().add_(eps)
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg / bias1, denom, value=-lr)
        return loss
