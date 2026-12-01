from types import SimpleNamespace

import pytest
import torch

from dmuon.optim import muon


def test_muon_rejects_tilelang_on_cuda_before_setup(monkeypatch):
    context = SimpleNamespace(device=torch.device("cuda:1"), forward_prefetch_depth=3)
    model = torch.nn.Module()
    model._dedicated_comm_ctx = context

    def unexpected_ns_setup(*args, **kwargs):
        pytest.fail("NewtonSchulz setup ran before validating the compute backend")

    monkeypatch.setattr(muon.NewtonSchulz, "__init__", unexpected_ns_setup)

    with pytest.raises(ValueError, match="Ascend 950DT"):
        muon.Muon(model, compute_backend="tilelang", forward_prefetch_depth=7)

    assert context.forward_prefetch_depth == 3


def test_muon_validates_tilelang_on_context_device_without_owned_parameters(monkeypatch):
    device = SimpleNamespace(type="npu", index=2)
    model = torch.nn.Module()
    model._dedicated_comm_ctx = SimpleNamespace(device=device)

    def unavailable_backend(selected_device, compute_backend):
        assert selected_device is device
        assert compute_backend == "tilelang"
        raise RuntimeError("TileLang with Ascend support is unavailable")

    monkeypatch.setattr(muon, "resolve_compute_backend", unavailable_backend)

    with pytest.raises(RuntimeError, match="TileLang with Ascend support"):
        muon.Muon(model, compute_backend="tilelang")

    assert not hasattr(model._dedicated_comm_ctx, "forward_prefetch_depth")


@pytest.mark.parametrize("compute_backend", ["auto", "torch"])
def test_muon_preserves_lazy_compute_selection_for_empty_models(monkeypatch, compute_backend):
    device = SimpleNamespace(type="npu", index=2)
    model = torch.nn.Module()
    model._dedicated_comm_ctx = SimpleNamespace(device=device)

    def unexpected_compute_selection(*args, **kwargs):
        pytest.fail("Constructor probed the backend without an explicit TileLang request")

    monkeypatch.setattr(muon, "get_device_module", lambda device: object())
    monkeypatch.setattr(muon, "resolve_compute_backend", unexpected_compute_selection)

    optimizer = muon.Muon(model, compute_backend=compute_backend)

    assert optimizer._compute_backend == compute_backend
    assert len(optimizer.param_groups) == 2
