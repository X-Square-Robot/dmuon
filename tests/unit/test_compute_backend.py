import sys
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

import dmuon.backend as backend
from dmuon.backend import torch as reference
from dmuon.optim.muon import Muon


def test_selector_defaults_to_tilelang_on_950dt_and_honors_torch_override(monkeypatch):
    tilelang = import_module("dmuon.backend.tilelang")
    fast = object()
    monkeypatch.setattr(tilelang, "compute", fast, raising=False)
    monkeypatch.setattr(backend, "_is_950dt", lambda index: index == 1)
    monkeypatch.setattr(backend, "_tilelang_import_error", lambda: None)
    target = SimpleNamespace(type="npu", index=1)
    other = SimpleNamespace(type="npu", index=0)
    assert backend.resolve_compute_backend(target) is fast
    assert backend.resolve_compute_backend(other) is reference
    with pytest.raises(ValueError, match="950DT"):
        backend.resolve_compute_backend(other, compute_backend="tilelang")
    assert backend.resolve_compute_backend(target, compute_backend="torch") is reference
    with pytest.raises(ValueError, match="compute_backend"):
        backend.resolve_compute_backend(target, compute_backend="typo")
    for device in ("cpu", "cuda:0"):
        assert backend.resolve_compute_backend(torch.device(device)) is reference
        with pytest.raises(ValueError, match="requires an Ascend 950DT"):
            backend.resolve_compute_backend(torch.device(device), compute_backend="tilelang")


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_public_compute_apis_reject_explicit_tilelang_on_non_npu(device):
    ns = import_module("dmuon.optim.newton_schulz")
    clip = import_module("dmuon.fast_clip")
    matrix = SimpleNamespace(device=torch.device(device))
    selector = ns.NewtonSchulz(kernel="cublas")
    calls = (
        lambda: ns.direct_newton_schulz(matrix, compute_backend="tilelang"),
        lambda: ns.newton_schulz(matrix, compute_backend="tilelang"),
        lambda: ns.gram_newton_schulz(matrix, deterministic=True, compute_backend="tilelang"),
        lambda: selector.local(matrix, 5, compute_backend="tilelang"),
        lambda: clip.clip_grad_norm_buckets_((), None, device=device, compute_backend="tilelang"),
    )
    for call in calls:
        with pytest.raises(ValueError, match="requires an Ascend 950DT"):
            call()


def test_tilelang_segmented_clip_keeps_explicit_device_for_empty_buckets(monkeypatch):
    clip = import_module("dmuon.fast_clip")
    target = SimpleNamespace(type="npu", index=1)
    monkeypatch.setattr(clip, "torch", SimpleNamespace(device=lambda device: device))
    monkeypatch.setattr(clip, "supports_tilelang_clip", lambda *args, **kwargs: True)
    monkeypatch.setitem(
        sys.modules,
        "dmuon.backend.tilelang.segmented_clip",
        SimpleNamespace(clip_grad_norm_buckets_tilelang=lambda *args, device, **kwargs: device),
    )
    assert clip.clip_grad_norm_buckets_((), None, device=target, compute_backend="tilelang") is target


def test_public_newton_schulz_forwards_configuration(monkeypatch):
    ns = import_module("dmuon.optim.newton_schulz")
    mock = SimpleNamespace(
        gram_newton_schulz=lambda *args: args, direct_newton_schulz=lambda *args: args
    )
    monkeypatch.setattr(ns, "resolve_compute_backend", lambda device, compute_backend="auto": mock)
    matrix = torch.ones(3, 2)
    coeffs = [(1.0, 2.0, 3.0)]
    assert ns.gram_newton_schulz_local(matrix, 4, 1e-6, coeffs, [2], False) == (
        matrix,
        4,
        1e-6,
        coeffs,
        [2],
        False,
    )
    assert ns.direct_newton_schulz(matrix, 1, 1e-4, coeffs) == (matrix, 1, 1e-4, coeffs)


@pytest.mark.parametrize(
    ("error_type", "message"),
    [
        (ImportError, "tilelang is missing"),
        (OSError, "libascendcl.so could not load"),
        (RuntimeError, "Cannot find libraries: libtilelang.so\nList of candidates:\n/opt/tilelang"),
    ],
)
def test_tilelang_load_error_falls_back_once_and_explicit_request_fails(
    monkeypatch, caplog, error_type, message
):
    import_attempts = []

    def fail_to_import(module):
        import_attempts.append(module)
        raise error_type(message)

    monkeypatch.setattr(backend, "_is_950dt", lambda index: index == 1)
    monkeypatch.setattr(backend, "_tilelang_fallback_warned", False)
    monkeypatch.setattr(backend, "import_module", fail_to_import)
    dispatch = import_module("dmuon.optim.syrk_dispatch")
    target = SimpleNamespace(type="npu", index=1)
    monkeypatch.setattr(dispatch, "default_device", lambda: target)

    backend._tilelang_import_error.cache_clear()
    try:
        # These selections must not probe the optional backend or warn.
        assert backend.resolve_compute_backend(target, compute_backend="torch") is reference
        assert backend.resolve_compute_backend(torch.device("cuda:0")) is reference
        assert backend.resolve_compute_backend(SimpleNamespace(type="npu", index=0)) is reference
        assert not import_attempts
        assert not caplog.records

        with pytest.raises(RuntimeError, match="USE_ASCEND=ON") as caught:
            backend.resolve_compute_backend(target, compute_backend="tilelang")
        assert message in str(caught.value)
        assert not caplog.records

        assert backend.resolve_compute_backend(target) is reference
        assert backend.resolve_compute_backend(target) is reference
        assert dispatch.get_backend_status()["compute_backend"] == "torch"
        assert import_attempts == ["dmuon.backend.tilelang.compute"]
        notices = [record.getMessage() for record in caplog.records if record.name == backend.__name__]
        assert len(notices) == 1
        assert message in notices[0]
        assert "USE_ASCEND=ON" in notices[0]
        assert "compute_backend='torch'" in notices[0]
    finally:
        backend._tilelang_import_error.cache_clear()


def test_tilelang_probe_propagates_unexpected_errors(monkeypatch):
    def fail_to_import(module):
        raise RuntimeError("unexpected error in the selected backend")

    monkeypatch.setattr(backend, "import_module", fail_to_import)
    monkeypatch.setattr(backend, "_is_950dt", lambda index: True)
    backend._tilelang_import_error.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="unexpected error in the selected backend"):
            backend.resolve_compute_backend(SimpleNamespace(type="npu", index=1))
    finally:
        backend._tilelang_import_error.cache_clear()


def test_explicit_cublas_uses_torch_while_npu_auto_can_use_tilelang(monkeypatch):
    ns = import_module("dmuon.optim.newton_schulz")
    mock = SimpleNamespace(gram_newton_schulz=lambda *args: ("selected", args))
    monkeypatch.setattr(ns, "resolve_compute_backend", lambda _device, compute_backend="auto": mock)
    monkeypatch.setattr(ns, "_torch_gram_newton_schulz", lambda *args: ("torch", args))
    matrix = torch.ones(3, 2)

    for kwargs in ({"kernel": "cublas"}, {"deterministic": True}):
        selector = ns.NewtonSchulz(**kwargs)
        assert selector.local(matrix, 4)[0] == "torch"

    automatic = ns.NewtonSchulz()
    npu_matrix = SimpleNamespace(device=SimpleNamespace(type="npu"))
    result = automatic.local(npu_matrix, 4, compute_backend="tilelang")
    assert result[0] == "selected"
    assert result[1][-1] is automatic.deterministic

    for kwargs in ({"kernel": "cublas"}, {"deterministic": True}):
        selector = ns.NewtonSchulz(**kwargs)
        with pytest.raises(ValueError, match="CUDA-only"):
            selector.local(npu_matrix, 4)


def test_public_deterministic_gram_ns_uses_torch_reference(monkeypatch):
    ns = import_module("dmuon.optim.newton_schulz")
    monkeypatch.setattr(
        ns,
        "resolve_compute_backend",
        lambda _device: (_ for _ in ()).throw(AssertionError("auto backend was selected")),
    )
    expected = object()
    monkeypatch.setattr(ns, "_torch_gram_newton_schulz", lambda *args: expected)
    assert ns.gram_newton_schulz(torch.ones(3, 2), deterministic=True) is expected
    npu_matrix = SimpleNamespace(device=SimpleNamespace(type="npu"))
    with pytest.raises(ValueError, match="CUDA-only"):
        ns.gram_newton_schulz(npu_matrix, deterministic=True)


def test_muon_ns_compute_forwards_optimizer_backend():
    opt = SimpleNamespace(
        _ns=SimpleNamespace(local=lambda *args, **kwargs: (args, kwargs)),
        _ns_steps=5,
        _compute_backend="tilelang",
    )
    matrix = SimpleNamespace(device=SimpleNamespace(type="npu"))
    args, kwargs = Muon._ns_compute(opt, matrix, is_tp=False)
    assert args == (matrix, 5)
    assert kwargs == {"compute_backend": "tilelang"}


@pytest.mark.parametrize("nesterov", [False, True])
def test_owner_update_keeps_state_dtype_and_group_decay(monkeypatch, nesterov):
    # CPU tensors exercise the same owner loop; there is no asynchronous CPU stream.
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    owned = torch.tensor([[1.0, -2.0], [3.0, 4.0]])
    expected = owned.clone()
    dp = SimpleNamespace(
        _owned_data=owned, tp_group=None, is_dtensor=False, _optim_dtype=torch.float32
    )
    opt = SimpleNamespace(
        state={},
        _device_module=SimpleNamespace(current_stream=lambda: None),
        _nesterov=nesterov,
        _tp_distributed_gram_enabled=lambda: False,
        _first_step_progress_shape=lambda *args, **kwargs: None,
        _profile_event_start=lambda name: None,
        _profile_event_end=lambda token: None,
        _profile_add=lambda *args: None,
        _ns_compute=lambda value, is_tp: value,
    )
    group = {"lr": 0.1, "weight_decay": 0.01, "momentum": 0.9}
    buffer = torch.zeros_like(owned)
    for step in range(2):
        grad = torch.tensor([[0.25, 0.5], [-0.5, 2.0]]) + step
        dp._reduced_grad = grad.to(torch.bfloat16)
        buffer.mul_(0.9).add_(grad)
        update = grad.add(buffer, alpha=0.9) if nesterov else buffer
        expected.mul_(0.999).add_(update, alpha=-0.1 * 0.2 * 2**0.5)
        Muon._step_muon_params(opt, [dp], group)
        torch.testing.assert_close(owned, expected)
        torch.testing.assert_close(opt.state[id(dp)]["momentum_buffer"], buffer)
        assert dp._reduced_grad is None
