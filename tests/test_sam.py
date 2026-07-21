"""
Unit tests for the SAM optimizer wrapper.

Run: pytest tests/test_sam.py -v
"""
import torch
import torch.nn as nn

from src.sam import SAM


def _make_model_and_optimizer():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = SAM(model.parameters(), torch.optim.AdamW, rho=0.05, lr=1e-2)
    return model, optimizer


def _loss(model):
    x = torch.randn(8, 4)
    y = torch.randint(0, 2, (8,))
    return nn.functional.cross_entropy(model(x), y)


class TestSAM:
    def test_first_step_perturbs_weights(self):
        model, opt = _make_model_and_optimizer()
        w0 = model.weight.data.clone()
        _loss(model).backward()
        opt.first_step(zero_grad=True)
        assert not torch.allclose(model.weight.data, w0)

    def test_second_step_restores_then_updates(self):
        """After second_step, weights must differ from BOTH the original
        (base optimizer stepped) and the perturbed point (restored first)."""
        torch.manual_seed(1)
        model, opt = _make_model_and_optimizer()
        w0 = model.weight.data.clone()
        _loss(model).backward()
        opt.first_step(zero_grad=True)
        w_perturbed = model.weight.data.clone()
        _loss(model).backward()
        opt.second_step(zero_grad=True)
        assert not torch.allclose(model.weight.data, w_perturbed)
        assert not torch.allclose(model.weight.data, w0)
        # The step should start from the restored w0, not the perturbed point:
        # AdamW's first update is bounded by ~lr per element
        assert (model.weight.data - w0).abs().max() < 0.1

    def test_scheduler_drives_base_optimizer(self):
        """param_groups are shared, so LR schedulers affect the base AdamW."""
        model, opt = _make_model_and_optimizer()
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.1)
        sched.step()
        assert opt.base_optimizer.param_groups[0]["lr"] == 1e-3

    def test_state_dict_roundtrip(self):
        model, opt = _make_model_and_optimizer()
        _loss(model).backward()
        opt.first_step(zero_grad=True)
        _loss(model).backward()
        opt.second_step(zero_grad=True)

        sd = opt.state_dict()
        model2, opt2 = _make_model_and_optimizer()
        opt2.load_state_dict(sd)
        # Adam moments must survive the roundtrip
        base_state = list(opt2.base_optimizer.state.values())
        assert base_state and "exp_avg" in base_state[0]
