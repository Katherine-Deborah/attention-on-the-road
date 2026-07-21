"""
SAM — Sharpness-Aware Minimization.

Reference: Foret et al. 2021, "Sharpness-Aware Minimization for Efficiently
Improving Generalization" (https://arxiv.org/abs/2010.01412), following the
widely-used davda54/sam reference implementation pattern.

SAM is not a drop-in optimizer: each batch takes TWO forward+backward passes.

    1. Normal forward+backward at the current weights w.
    2. first_step():  climb to the (approximate) worst point in an
       ε-neighborhood — w_adv = w + rho * g / ||g|| — and zero grads.
    3. Second forward+backward at w_adv (the "sharpness-aware" gradient).
    4. second_step(): restore the original w, then take the base optimizer's
       step using the gradient computed at w_adv.

Minimizing loss at the worst nearby point flattens the loss landscape, which
empirically improves generalization for ViTs trained from scratch on small
data (Chen et al. 2022, "When Vision Transformers Outperform ResNets...").

Expect roughly 2x epoch time versus the base optimizer alone.
"""
import torch
import torch.nn as nn


def disable_running_stats(model: nn.Module):
    """
    Freeze BatchNorm running-stat updates (momentum=0) for SAM's second
    forward pass. Without this, running stats get updated from activations
    at the *perturbed* weights — twice per batch — and eval (which uses the
    running stats at the restored weights) sees corrupted statistics.
    """
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.backup_momentum = m.momentum
            m.momentum = 0


def enable_running_stats(model: nn.Module):
    """Restore BatchNorm momentum saved by disable_running_stats."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and hasattr(m, "backup_momentum"):
            m.momentum = m.backup_momentum


class SAM(torch.optim.Optimizer):
    """
    Wrap a base optimizer (e.g. AdamW) with the SAM two-step update.

    Usage:
        optimizer = SAM(model.parameters(), torch.optim.AdamW,
                        rho=0.05, lr=3e-4, weight_decay=1e-4)
        ...
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.first_step(zero_grad=True)
        criterion(model(x), y).backward()   # 2nd pass at perturbed weights
        optimizer.second_step(zero_grad=True)
    """

    def __init__(self, params, base_optimizer_cls, rho: float = 0.05, **kwargs):
        assert rho >= 0, f"rho must be non-negative, got {rho}"
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)

        self.base_optimizer = base_optimizer_cls(self.param_groups, **kwargs)
        # Share param_groups so LR schedulers driving this wrapper also
        # drive the base optimizer.
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False):
        """Perturb weights to the worst point in the ε-neighborhood."""
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                p.add_(p.grad * scale)  # climb to w + rho * g/||g||
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False):
        """Restore original weights, then step with the perturbed gradient."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or "old_p" not in self.state[p]:
                    continue
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        """
        Full SAM step via closure (must re-do forward+backward).
        Provided for API completeness; train.py calls first/second_step
        explicitly instead.
        """
        assert closure is not None, (
            "SAM.step requires a closure that re-runs forward+backward"
        )
        closure = torch.enable_grad()(closure)
        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self) -> torch.Tensor:
        # Compute on the shared device of the first param to support MPS/CUDA
        shared_device = self.param_groups[0]["params"][0].device
        return torch.norm(
            torch.stack([
                p.grad.norm(p=2).to(shared_device)
                for group in self.param_groups
                for p in group["params"]
                if p.grad is not None
            ]),
            p=2,
        )

    # ── Checkpointing ────────────────────────────────────────────────────
    # Bundle the base optimizer's state (Adam moments live there) alongside
    # SAM's own state so resume restores both.

    def state_dict(self):
        return {
            "base": self.base_optimizer.state_dict(),
            "sam": super().state_dict(),
        }

    def load_state_dict(self, state_dict):
        if "base" in state_dict and "sam" in state_dict:
            super().load_state_dict(state_dict["sam"])
            self.base_optimizer.load_state_dict(state_dict["base"])
        else:  # plain (non-SAM) checkpoint: load into the base optimizer
            self.base_optimizer.load_state_dict(state_dict)
        self.param_groups = self.base_optimizer.param_groups
