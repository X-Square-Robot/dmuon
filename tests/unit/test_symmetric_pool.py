"""Byte-ring sizing, stream dependencies, and pool lifecycle without requiring CUDA."""
from collections import Counter
from types import SimpleNamespace
import random

import pytest
import torch

from dmuon import MatrixLayout
from dmuon._pool import plan
from dmuon._pool.runtime import ACTIVE, DISABLED, READY, PoolGroup, PoolRuntime


class Stream:
    def __init__(self):
        self.waits = []

    def wait_event(self, event):
        self.waits.append(event)


def test_release_dependency_reaches_every_overlapping_successor():
    # A and C may run concurrently on different streams. Waiting A on B's
    # release event must keep the uncovered sub-interval [512, 1024) for C.
    ring = plan.ByteRing(base=0, cap=1024)
    prior = object()
    lid_b, lo_b, hi_b = ring.acquire(1024, Stream())
    assert (lo_b, hi_b) == (0, 1024)
    ring.release(lid_b, prior)
    a, c = Stream(), Stream()
    res_a = ring.acquire(512, a)
    res_c = ring.acquire(512, c)
    assert res_a is not None and res_c is not None
    assert (res_a[1], res_a[2]) == (0, 512)
    assert (res_c[1], res_c[2]) == (512, 1024)
    assert a.waits == c.waits == [prior]
    # Both halves are currently held, so a third acquire conflicts cleanly.
    assert ring.acquire(512, Stream()) is None


def test_ring_capacity_and_layout_cases():
    # Homogeneous: exact K * s with zero tail waste
    assert plan.ring_capacity([4096, 4096, 4096, 4096], active_window=2) == 8192
    assert plan.ring_capacity([4096, 4096, 4096, 4096], active_window=3) == 12288
    assert plan.ring_capacity([4096, 4096, 4096], active_window=2, extra_delay=1) == 12288

    # K = 1: single live block at a time never wraps onto a live block
    assert plan.ring_capacity([512, 2048, 1024], active_window=1) == 2048

    # Heterogeneous K >= 2: top_k_sum + s_max
    assert plan.ring_capacity([4096, 8192, 4096, 8192], active_window=2) == (8192 + 8192) + 8192
    assert plan.ring_capacity([1024, 2048, 512], active_window=2, extra_delay=1) == (2048 + 1024) + 2 * 2048

    # Mixed ZeRO-2 (persistent) + ZeRO-3 (ring): persistent prefix never wrapped over
    static_offs, ring_base, ring_cap, total = plan.ring_layout(
        [1024, 2048, 2048, 512], [True, False, False, True], active_window=2
    )
    assert static_offs == {0: 0, 3: 1024}
    assert ring_base == 1536
    assert ring_cap == 4096
    assert total == 5632


@pytest.mark.parametrize('active_window', [1, 2, 3, 4])
@pytest.mark.parametrize('delay', [0, 1])
def test_byte_ring_never_collides_and_is_release_order_invariant(active_window, delay):
    """Randomized stress test across heterogeneous layers, forward/backward/eval
    loops, and rank-divergent host release order."""
    for seed in range(25):
        rng = random.Random(seed)
        sizes = [plan.align(rng.randint(512, 8192)) for _ in range(12)]
        cap = plan.ring_capacity(sizes, active_window, extra_delay=delay)
        ring_r0 = plan.ByteRing(base=0, cap=cap)
        ring_r1 = plan.ByteRing(base=0, cap=cap)
        live_r0: list[tuple[int, int, int]] = []
        live_r1: list[tuple[int, int, int]] = []

        # Run 120 acquisitions (mixing forward, backward, consecutive evals).
        # Both ranks release every lease within `active_window` acquisitions
        # (bounded FIFO age), while differing in host release timing (rank 0
        # releases eagerly; rank 1 releases lazily and may release a newer lease
        # early while still retiring the oldest lease once age hits active_window).
        for step in range(120):
            sz = sizes[step % len(sizes)]
            while live_r0 and (len(live_r0) >= active_window or step - live_r0[0][0] >= active_window):
                _birth, (lid, lo, hi) = live_r0.pop(0)
                ring_r0.release(lid, ('ev0', step, lid))
            if live_r0 and rng.random() < 0.35:
                _birth, (lid, lo, hi) = live_r0.pop(0)
                ring_r0.release(lid, ('ev0_early', step, lid))

            while live_r1 and (len(live_r1) >= active_window or step - live_r1[0][0] >= active_window):
                _birth, (lid, lo, hi) = live_r1.pop(0)
                ring_r1.release(lid, ('ev1', step, lid))
            if len(live_r1) >= 2 and rng.random() < 0.25:
                _birth, (lid, lo, hi) = live_r1.pop(1)
                ring_r1.release(lid, ('ev1_adj', step, lid))

            res0 = ring_r0.acquire(sz, Stream())
            res1 = ring_r1.acquire(sz, Stream())
            assert res0 is not None, f"ring_r0 conflicted (cap={cap}, sz={sz}, live={live_r0})"
            assert res1 is not None, f"ring_r1 conflicted (cap={cap}, sz={sz}, live={live_r1})"
            # Offsets MUST be identical across ranks regardless of release order!
            assert (res0[1], res0[2]) == (res1[1], res1[2])
            assert res0[1] % plan.ALIGN == 0 and res0[2] <= cap
            live_r0.append((step, res0))
            live_r1.append((step, res1))


def test_consecutive_forward_only_passes_never_exhaust_parameter_ring():
    """Consecutive forward-only passes (eval loops with no backward in between)
    must roll cleanly without out-of-plan errors."""
    sizes = [1024, 2048, 1024, 4096]
    cap = plan.ring_capacity(sizes, active_window=2)
    ring = plan.ByteRing(base=0, cap=cap)
    for _eval_pass in range(20):
        # Forward with prefetch_depth=1 (at most 2 live)
        held = []
        for i, sz in enumerate(sizes):
            if i == 0:
                held.append(ring.acquire(sz, Stream()))
            if i + 1 < len(sizes):
                held.append(ring.acquire(sizes[i + 1], Stream()))
            assert all(h is not None for h in held)
            lid, _, _ = held.pop(0)
            ring.release(lid, object())
        assert not held


def test_gradient_evacuation_waits_for_the_previous_reader_and_sets_group_base(monkeypatch):
    event, stream = object(), Stream()
    ring = plan.ByteRing(base=0, cap=1024)
    prev_lid, _, _ = ring.acquire(512, Stream())
    ring.release(prev_lid, event)
    ring.ptr = 0  # next acquire lands on [0, 512)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: stream)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)

    seen_bases = []

    def range_free(lo, hi):
        assert event in stream.waits
        assert (lo, hi) == (4096, 4096 + 512)
        return True

    pg = PoolGroup.__new__(PoolGroup)
    pg.group = SimpleNamespace(reduce_grads_enabled=True, replicate_grads_enabled=True,
                               _partial_reduce_by_param={})
    pg.rt = SimpleNamespace(
        state=ACTIVE, trace_forward_end=lambda: None,
        ptr_g=4096, g_static={}, g_ring=ring, range_free=range_free, stats=Counter(),
        ext=SimpleNamespace(
            set_group_base=lambda gidx, ptr: seen_bases.append((gidx, ptr)),
            arm=lambda *_: None,
        ),
    )
    pg.gidx, pg.g_bytes, pg.g_used, pg.g_lease, pg.params = 3, 512, False, None, []
    pg.pre_backward()
    assert pg.g_lease is not None
    assert pg.g_start == 0
    assert seen_bases == [(3, 4096)]


@pytest.mark.parametrize('local_partials', [{}, {123: object()}])
def test_gated_transport_does_not_depend_on_local_owner_partials(local_partials):
    ring = plan.ByteRing(base=0, cap=1024)
    pg = PoolGroup.__new__(PoolGroup)
    pg.group = SimpleNamespace(reduce_grads_enabled=True, replicate_grads_enabled=True,
                               _partial_reduce_by_param=local_partials, _pool_partial_pending=True)
    pg.rt = SimpleNamespace(state=ACTIVE, trace_forward_end=lambda: None, g_static={}, g_ring=ring)
    pg.gidx, pg.g_bytes, pg.g_used, pg.g_lease = 0, 512, False, None
    pg.pre_backward()
    assert pg.g_lease is None
    assert ring.ptr == 0  # gated group did not advance g_ring.ptr


@pytest.mark.parametrize('api_version', [None, 0, 1, 2])
def test_allocator_extension_api_is_checked_before_use(monkeypatch, api_version):
    from dmuon._pool import ext
    module = SimpleNamespace(api_version=api_version)
    monkeypatch.setattr(ext, 'import_module', lambda _name: module)
    ext.load.cache_clear()
    try:
        if api_version == 2:
            assert ext.load() is module
        else:
            with pytest.raises(RuntimeError, match='rebuild DMuon'):
                ext.load()
    finally:
        ext.load.cache_clear()


def test_registration_uses_cpu_agreements_and_matching_subgroup(monkeypatch):
    from dmuon import _comm

    native, control = object(), object()
    used = []
    raw = SimpleNamespace(set_agree=lambda fn: used.append(('agree', fn)),
                          create_pool_reduce=lambda *_: object(),
                          create_pool_bcast=lambda *_: object())
    monkeypatch.setattr(_comm, 'load', lambda: SimpleNamespace(get_unique_id=lambda: b'id',
                                                             Ctx=lambda *_: raw))
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda _g: 0)
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda _g: 2)
    monkeypatch.setattr(torch.distributed, 'get_global_rank', lambda _g, _r: 2)
    monkeypatch.setattr(torch.distributed, 'get_process_group_ranks', lambda _g: [2, 3])

    def new_group(**kwargs):
        assert kwargs == {'ranks': [2, 3], 'backend': 'gloo', 'use_local_synchronization': True}
        return control

    monkeypatch.setattr(torch.distributed, 'new_group', new_group)
    monkeypatch.setattr(torch.distributed, 'broadcast_object_list',
                        lambda obj, **kw: used.append(('id', kw)))

    def all_reduce(flag, **kw):
        assert flag.device.type == 'cpu'
        assert kw['group'] is control
        used.append(('flag', flag.item()))

    monkeypatch.setattr(torch.distributed, 'all_reduce', all_reduce)
    monkeypatch.setattr(torch.distributed, 'barrier', lambda **kw: used.append(('barrier', kw)))
    context = _comm.create_context(native)
    callback = next(x[1] for x in used if x[0] == 'agree')
    assert callback(True)
    assert not callback(False)
    context.create_pool_reduce(SimpleNamespace(_raw=object()), SimpleNamespace(_raw=object()),
                               [[(0, 16, 0, 0)]])
    context.create_pool_bcast(SimpleNamespace(_raw=object()), [[(0, 16, 0)]])
    assert ('id', {'src': 2, 'group': control}) in used
    assert ('barrier', {'group': control}) in used
    assert used.count(('barrier', {'group': control})) == 2


@pytest.mark.parametrize('remote_error', ['sizing', 'p_spec', 'protocol'])
def test_failed_activation_agrees_before_entering_device_registration(monkeypatch, remote_error):
    runtime = PoolRuntime.__new__(PoolRuntime)
    runtime.state = READY
    runtime.comm_ctx = SimpleNamespace(all_states=[], forward_prefetch_depth=1)
    runtime.groups, runtime.win_cur = [], 0
    runtime.comm_group = SimpleNamespace(size=lambda: 2)
    runtime.ext = None
    calls = []

    def gather(outputs, payload, **kwargs):
        other = list(payload)
        if remote_error == 'sizing':
            other[0] = 'invalid ring config'
        elif remote_error == 'p_spec':
            other[1] = ((1024,), (False,), 2, 0, (), 0, 2048)
        else:
            other[4] = (('DMUON_POOL_REDUCE', 'nccl'),)
        outputs[:] = [payload, tuple(other)]
        calls.append(1)

    monkeypatch.setattr(torch.distributed, 'all_gather_object', gather)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: pytest.fail('unsafe device activation'))
    runtime._activate()
    assert runtime.state == DISABLED
    assert len(calls) == 1


@pytest.mark.parametrize('state,registered,leased,expected', [
    (READY, True, True, False), (DISABLED, True, True, False),
    (ACTIVE, False, True, False), (ACTIVE, True, False, False),
    (ACTIVE, True, True, True),
])
def test_broadcast_requires_transport_and_active_storage(state, registered, leased, expected):
    calls = []
    group = PoolGroup.__new__(PoolGroup)
    group.rt = SimpleNamespace(state=state, bc=SimpleNamespace(run=lambda *args: calls.append(args))
                               if registered else None, stats=Counter())
    group.bc_region = 2
    group.p_lease = 0 if leased else None
    group.p_start = 512
    assert group.dispatch_broadcast() == expected
    assert calls == ([(2, 512)] if expected else [])


def test_frozen_region_targets_each_matrix_owner_without_model_tags():
    packed = torch.zeros(128, dtype=torch.bfloat16)
    matrices = torch.zeros(192, dtype=torch.bfloat16)
    group = PoolGroup.__new__(PoolGroup)
    group.esize = 2
    group.p_sub = {(1, 0): 0}
    group.matrix_offsets = {id(matrices): 512}
    group.group = SimpleNamespace(
        _packed_buf_by_owner={(1, 0): packed},
        _matrix_params=SimpleNamespace(broadcast_runs=[
            (matrices, 0, 64, (0, 0)), (matrices, 64, 128, (1, 0)),
        ]),
    )
    assert group.bcast_table() == [(0, 256, 1), (512, 128, 0), (640, 256, 1)]


@pytest.mark.parametrize('layout,shape', [
    (MatrixLayout.view(3, 4, 8), (12, 8)),
    (MatrixLayout.view(2, 3, 4, 8).permute(1, 0, 2, 3), (24, 8)),
    (MatrixLayout.view(3, 8, 2, 4).permute(0, 2, 1, 3), (3, 8, 8)),
])
def test_matrix_gradients_gather_into_the_requested_pool_views(layout, shape):
    from dmuon._backends.fsdp2.matrix_group import MatrixParamGroup
    from dmuon._core.layout_copy import CopyExecutor

    compiled = layout.compile(shape)
    gradient = torch.arange(torch.tensor(shape).prod(), dtype=torch.float32).view(shape)
    parameter = SimpleNamespace(grad=gradient.clone())
    parent = type('Parent', (), {})()
    parent._unsharded_param = parameter
    parent.layout = compiled
    units = [SimpleNamespace(_unsharded_param=SimpleNamespace(requires_grad=True),
                             matrix_spec=spec, _layout_grad=None, _grad_dtype=torch.bfloat16)
             for spec in compiled.matrices]
    group = MatrixParamGroup.__new__(MatrixParamGroup)
    group.entries = {parent: units}
    group.copy_executor = CopyExecutor()
    pool = torch.empty(gradient.numel(), dtype=torch.bfloat16)
    destinations = {id(unit): pool.narrow(0, unit.matrix_spec.offset, unit.matrix_spec.numel)
                    .view(unit.matrix_spec.shape) for unit in units}
    group.split_gradients(destinations)
    torch.testing.assert_close(pool, compiled.pack(gradient).to(torch.bfloat16), rtol=0, atol=0)
    assert parameter.grad is None
    assert all(u._layout_grad.data_ptr() == destinations[id(u)].data_ptr() for u in units)


@pytest.mark.parametrize('defer_env,expect_static', [('1', True), ('0', False)])
def test_compute_ring_specs_handles_root_deferred_sharded_adamw(monkeypatch, defer_env, expect_static):
    monkeypatch.setenv('DMUON_DEFER_SHARDED_ADAMW_REDUCE_TO_ROOT', defer_env)

    sharded_p = SimpleNamespace(uses_sharded_adamw=lambda: True)
    plain_p = SimpleNamespace(uses_sharded_adamw=lambda: False)
    g0 = SimpleNamespace(group=SimpleNamespace(params=[plain_p, sharded_p]), p_bytes=1024, g_bytes=1024)
    g1 = SimpleNamespace(group=SimpleNamespace(params=[plain_p, sharded_p]), p_bytes=2048, g_bytes=2048)
    g2 = SimpleNamespace(group=SimpleNamespace(params=[plain_p]), p_bytes=1536, g_bytes=1536)

    runtime = PoolRuntime.__new__(PoolRuntime)
    runtime.groups = [g0, g1, g2]
    runtime.comm_ctx = SimpleNamespace(
        all_states=[
            SimpleNamespace(group=g0.group, reshard_after_forward=True),
            SimpleNamespace(group=g1.group, reshard_after_forward=True),
            SimpleNamespace(group=g2.group, reshard_after_forward=True),
        ],
        forward_prefetch_depth=1,
    )

    (_p_spec, _g_spec, p_static, p_base, p_cap, p_bytes,
     g_static, g_base, g_cap, g_bytes) = runtime._compute_ring_specs()

    if expect_static:
        assert p_static == {0: 0, 1: 1024}
        assert g_static == {0: 0, 1: 1024}
        assert p_base == 3072 and g_base == 3072
        assert p_cap == 1536 and g_cap == 1536
        assert p_bytes == 4608 and g_bytes == 4608
    else:
        assert p_static == {} and g_static == {}
        assert p_base == 0 and g_base == 0
        # top_live(2) = 2048 + 1536 = 3584, plus s_max = 2048 -> 5632
        assert p_cap == 5632 and g_cap == 5632
        assert p_bytes == 5632 and g_bytes == 5632


def test_setup_nccl_sdk_discovery(monkeypatch, tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location('dmuon_setup_mod', Path(__file__).parents[2] / 'setup.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Explicit disable via DMUON_NCCL_ROOT=0
    monkeypatch.setenv('DMUON_NCCL_ROOT', '0')
    assert mod._discover_nccl_sdk('/fake/cuda') is None

    # Valid explicit SDK path
    sdk = tmp_path / 'nccl_ok'
    (sdk / 'include').mkdir(parents=True)
    (sdk / 'lib').mkdir()
    (sdk / 'include' / 'nccl.h').write_text('#define NCCL_MAJOR 2\n#define NCCL_MINOR 30\n#define NCCL_PATCH 4\n')
    (sdk / 'include' / 'nccl_device.h').write_text('// device api\n')
    (sdk / 'lib' / 'libnccl.so.2').write_bytes(b'')
    monkeypatch.setattr(mod, '_nvcc_supports_sm90', lambda _c: True)
    monkeypatch.setenv('DMUON_NCCL_ROOT', str(sdk))
    assert mod._discover_nccl_sdk('/fake/cuda') == (sdk / 'include', sdk / 'lib')

    # Invalid explicit SDK path raises immediately
    bad = tmp_path / 'nccl_bad'
    bad.mkdir()
    monkeypatch.setenv('DMUON_NCCL_ROOT', str(bad))
    with pytest.raises(RuntimeError, match='DMUON_NCCL_ROOT'):
        mod._discover_nccl_sdk('/fake/cuda')

    # Unset DMUON_NCCL_ROOT auto-detects from CUDA_HOME when compatible
    monkeypatch.delenv('DMUON_NCCL_ROOT', raising=False)
    assert mod._discover_nccl_sdk(str(sdk)) == (sdk / 'include', sdk / 'lib')


def test_ineligible_ownership_domain_reduce_semantics(monkeypatch):
    from dmuon._pool.runtime import _ineligible

    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda _dev: (9, 0))
    base_group = SimpleNamespace(
        device=torch.device('cuda:0'),
        _comm_dtype=torch.bfloat16,
        _packed_buf_by_owner={(0, 0): object()},
        _matrix_params=None,
        _dp_group=SimpleNamespace(size=lambda: 8),
        _grad_reduce_op='avg',
        _grad_scale=1.0,
        params=[],
    )
    assert _ineligible(base_group) is None

    sum_group = SimpleNamespace(**{**base_group.__dict__, '_grad_reduce_op': 'sum'})
    assert _ineligible(sum_group) is None

    scaled_group = SimpleNamespace(**{**base_group.__dict__, '_grad_scale': 0.5})
    assert _ineligible(scaled_group) is None

    bad_op_group = SimpleNamespace(**{**base_group.__dict__, '_grad_reduce_op': 'min'})
    assert _ineligible(bad_op_group) == 'AVG or SUM gradient reduction required'

    bad_scale_group = SimpleNamespace(**{**base_group.__dict__, '_grad_scale': float('nan')})
    assert _ineligible(bad_scale_group) == 'finite grad_scale required'


def test_setup_build_cuda_master_switch(monkeypatch):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location('dmuon_setup_mod2', Path(__file__).parents[2] / 'setup.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setenv('DMUON_BUILD_CUDA', '0')
    exts, cmdclass = mod._extension_config()
    assert exts == []
    assert cmdclass == {}


def test_backend_status_reports_native_extensions():
    import dmuon

    st = dmuon.get_backend_status()
    for key in ('fast_clip_cuda', 'layout_copy_cuda', 'pool_steer', 'comm_cuda'):
        assert key in st
        assert isinstance(st[key], bool)


def test_pool_strict_mode_raises_on_disable(monkeypatch):
    import dmuon._pool.runtime as pr

    monkeypatch.setattr(pr, '_switch', None)
    monkeypatch.setattr(pr, '_strict', None)
    monkeypatch.setenv('DMUON_POOL', 'strict')
    assert pr.requested() is True
    assert pr.strict_requested() is True

    rt = PoolRuntime.__new__(PoolRuntime)
    rt.ext = None
    with pytest.raises(RuntimeError, match='DMUON_POOL=strict: missing comm'):
        rt._disable('missing comm')


def test_group_init_attaches_pool_on_strict_mode():
    """Regression: DedicatedParamGroup must attach the pool for DMUON_POOL=strict, not only '1'."""
    import inspect
    from dmuon._backends.fsdp2.group import DedicatedParamGroup

    src = inspect.getsource(DedicatedParamGroup.__init__)
    assert '"strict"' in src or "'strict'" in src


def test_setup_validate_nccl_sdk_multiarch(tmp_path):
    """Regression: _validate_nccl_sdk discovers Ubuntu multiarch lib/x86_64-linux-gnu/libnccl.so.2."""
    import importlib.util
    from pathlib import Path

    setup_path = Path(__file__).resolve().parents[2] / 'setup.py'
    spec = importlib.util.spec_from_file_location('_dmuon_setup_probe', setup_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    inc = tmp_path / 'include'
    inc.mkdir()
    (inc / 'nccl.h').write_text('#define NCCL_MAJOR 2\n#define NCCL_MINOR 31\n#define NCCL_PATCH 2\n')
    (inc / 'nccl_device.h').write_text('// stub\n')
    libdir = tmp_path / 'lib' / 'x86_64-linux-gnu'
    libdir.mkdir(parents=True)
    (libdir / 'libnccl.so.2').write_bytes(b'')

    res = mod._validate_nccl_sdk(tmp_path)
    assert res == (inc, libdir)


def test_multi_domain_pool_runtime_isolation_and_single_microbatch_reset():
    """Multiple ownership domains share one comm_ctx without colliding on gidx, live_ranges, or begin_microbatch."""
    from types import SimpleNamespace
    import dmuon._pool.runtime as pr

    class FakeExt:
        def __init__(self):
            self.begin_calls = 0
            self.modes = []
            self.live = [1000, 64, 5000, 128]

        def begin_microbatch(self):
            self.begin_calls += 1

        def live_ranges(self):
            return list(self.live)

        def set_mode(self, m):
            self.modes.append(m)

    ext = FakeExt()
    comm_ctx = SimpleNamespace()

    def make_rt(ptr_g, nbytes):
        rt = PoolRuntime.__new__(PoolRuntime)
        rt.comm_ctx = comm_ctx
        rt.state = pr.ACTIVE
        rt.need_begin = True
        rt.microbatches = 0
        rt.groups = [SimpleNamespace(mb_reset=lambda: None, end_backward=lambda: None)]
        rt.ext = ext
        rt.ptr_g = ptr_g
        rt.pool_g = torch.empty(nbytes, dtype=torch.uint8)
        rt.active_fwd_depth = 2
        pr._runtimes.add(rt)
        return rt

    rt_dense = make_rt(1000, 512)
    rt_expert = make_rt(5000, 512)
    comm_ctx._dmuon_pool_runtimes = {(1, 0): rt_dense, (2, 0): rt_expert}
    comm_ctx._dmuon_pool_runtime = rt_dense

    assert pr.runtimes_of(comm_ctx) == (rt_dense, rt_expert)

    # on_forward_hook must call ext.begin_microbatch() exactly once across both runtimes.
    pr.on_forward_hook(comm_ctx)
    assert ext.begin_calls == 1
    assert rt_dense.microbatches == 1 and rt_expert.microbatches == 1
    assert not rt_dense.need_begin and not rt_expert.need_begin

    # Repeated forward hooks inside the same microbatch must not reset again.
    pr.on_forward_hook(comm_ctx)
    assert ext.begin_calls == 1

    # live_ranges_rel must only report steered tensors inside each runtime's own pool_g.
    assert rt_dense.live_ranges_rel() == [(0, 64)]
    assert rt_expert.live_ranges_rel() == [(0, 128)]

    # Disabling one runtime must not turn off steering while another runtime is still active.
    pr._strict = False
    rt_expert._disable("test non-strict fallback")
    assert 0 not in ext.modes

    # end_backward resets need_begin for the next microbatch.
    pr.end_backward(comm_ctx)
    assert rt_dense.need_begin is True
    pr._runtimes.discard(rt_dense)
    pr._runtimes.discard(rt_expert)


def test_pool_group_supports_grad_reduce_op_and_grad_scale():
    """Pool eligibility and kernel_scale support AVG/SUM and non-unit grad_scale (e.g. EP=2 expert domain)."""
    from types import SimpleNamespace
    import dmuon._pool.runtime as pr

    g_avg = SimpleNamespace(
        device=torch.device('cuda', 0),
        _comm_dtype=torch.bfloat16,
        _packed_buf_by_owner={(0, 0): torch.empty(16, dtype=torch.bfloat16)},
        _dp_group=SimpleNamespace(size=lambda: 4),
        _grad_reduce_op='avg',
        _grad_scale=0.5,
        params=[],
    )
    g_sum = SimpleNamespace(
        device=torch.device('cuda', 0),
        _comm_dtype=torch.bfloat16,
        _packed_buf_by_owner={(0, 0): torch.empty(16, dtype=torch.bfloat16)},
        _dp_group=SimpleNamespace(size=lambda: 4),
        _grad_reduce_op='sum',
        _grad_scale=0.25,
        params=[],
    )
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 9:
        assert pr._ineligible(g_avg) is None
        assert pr._ineligible(g_sum) is None

    rt = SimpleNamespace(
        grad_scale=1.0 / 4,
        hsdp=False,
        comm_group=SimpleNamespace(rank=lambda: 0),
        win_cur=0,
        win_cur_by_owner={},
    )
    pg_avg = pr.PoolGroup(rt, g_avg, 0)
    pg_sum = pr.PoolGroup(rt, g_sum, 1)
    assert pg_avg.steer_gidx != pg_sum.steer_gidx
    assert pg_avg.kernel_scale == pytest.approx(0.5 / 4.0)
    assert pg_sum.kernel_scale == pytest.approx(0.25)


def test_learn_rejects_stale_size_and_dtype_mismatch():
    """_learn() must reject traced signatures whose size != gbytes or dtype != _comm_dtype."""
    from types import SimpleNamespace
    import dmuon._pool.runtime as pr

    added = []
    removed = []

    class FakeExt:
        def range_live(self, lo, hi):
            return False

        def lookup(self, ptr):
            return self._next_key

        def remove_steer(self, pid):
            removed.append(pid)

        def add_steer_group(self, *args):
            added.append(args)

    ext = FakeExt()
    p = SimpleNamespace(name="w")
    pg = pr.PoolGroup.__new__(pr.PoolGroup)
    pg.rt = SimpleNamespace(
        ext=ext,
        pool_g=torch.empty(64, dtype=torch.uint8),
        stats={"grad_busy": 0, "learned": 0, "relearned": 0, "unsteerable": 0},
    )
    pg.group = SimpleNamespace(_comm_dtype=torch.bfloat16)
    pg.gidx = 0
    pg.steer_gidx = 7
    pg.gbytes = {id(p): 32}
    pg.goff = {id(p): 0}
    pg.pid = {id(p): 42}

    bf16_grad = torch.empty(16, dtype=torch.bfloat16)  # 32 bytes
    fp32_grad = torch.empty(8, dtype=torch.float32)    # 32 bytes, wrong dtype

    # 1) Stale larger traced allocation (key[3] == 64 != nb == 32) must be rejected.
    ext._next_key = [0, 1, 2, 64]
    pg._learn(p, bf16_grad, slot=1024, relearn=False)
    assert added == [] and pg.rt.stats["unsteerable"] == 1

    # 2) Matching size (32) but wrong dtype (fp32 vs bf16) must be rejected.
    ext._next_key = [0, 1, 2, 32]
    pg._learn(p, fp32_grad, slot=1024, relearn=False)
    assert added == [] and pg.rt.stats["unsteerable"] == 2

    # 3) Exact size and dtype match must register steer rule cleanly.
    ext._next_key = [0, 1, 2, 32]
    pg._learn(p, bf16_grad, slot=1024, relearn=False)
    assert len(added) == 1 and removed == [42] and pg.rt.stats["learned"] == 1


def test_partial_reduce_rank_symmetric_fallback_prevents_stale_accum():
    """After a partial MB0 reduce, MB1 full-group reduce must fall back to NCCL on ALL ranks
    (even a rank whose own owned params already have _reduced_grad) to prevent stale-window
    accumulation and rank-asymmetric kernel/NCCL deadlock; MB2 then resumes kernel reduce."""
    from types import SimpleNamespace
    import dmuon._pool.runtime as pr

    def make_pg(owner_a: bool, owner_b: bool):
        pA = SimpleNamespace(is_owner=owner_a, _reduced_grad=torch.zeros(4) if owner_a else None)
        pB = SimpleNamespace(is_owner=owner_b, _reduced_grad=None)
        pg = pr.PoolGroup.__new__(pr.PoolGroup)
        pg.params = [pA, pB]
        pg.goff = {id(pA): 0, id(pB): 16}
        pg.accumulate = True
        pg._reduced_param_ids = {id(pA)}  # MB0 only reduced pA on both ranks
        pg._native_reduce_this_step = False
        pg.rt = SimpleNamespace(stats={"kernel_partial_calls": 0})
        return pg, pA, pB

    # Rank 0 owns pA (already has _reduced_grad != None); Rank 1 owns pB (_reduced_grad is None).
    pg_r0, pA_r0, pB_r0 = make_pg(owner_a=True, owner_b=False)
    pg_r1, pA_r1, pB_r1 = make_pg(owner_a=False, owner_b=True)

    # MB1 arrives with full group [pA, pB]: BOTH ranks must return False (fall back to NCCL)!
    assert pg_r0._dispatch_kernel([pA_r0, pB_r0]) is False
    assert pg_r1._dispatch_kernel([pA_r1, pB_r1]) is False
    assert pg_r0.rt.stats["kernel_partial_calls"] == 1
    assert pg_r1.rt.stats["kernel_partial_calls"] == 1

    # Once reset_accumulate() runs at step boundary, _reduced_param_ids and accumulate clear.
    pg_r0.reset_accumulate()
    assert pg_r0.accumulate is False and pg_r0._reduced_param_ids == set()


def test_native_reduce_this_step_blocks_kernel_transition():
    """Once native reduce runs for a group in a step, kernel reduce stays disabled until reset_accumulate."""
    from types import SimpleNamespace
    import dmuon._pool.runtime as pr

    pA = SimpleNamespace(is_owner=True, _reduced_grad=torch.zeros(4))
    pg = pr.PoolGroup.__new__(pr.PoolGroup)
    pg.params = [pA]
    pg.goff = {id(pA): 0}
    pg.accumulate = False
    pg._reduced_param_ids = set()
    pg._native_reduce_this_step = True
    pg.armed = []
    pg._grads = {}
    pg.rt = SimpleNamespace(state=pr.ACTIVE, ext=None, pr=object(), stats={"kernel_partial_calls": 0})
    pg.region = 0

    assert pg._dispatch_kernel([pA]) is False
    assert pg._dispatch_reduce([pA]) is False

    pg.reset_accumulate()
    assert pg._native_reduce_this_step is False


def test_notify_zero_grad_and_step_scoped_to_comm_ctx():
    """notify_zero_grad(ctx_a) / notify_optimizer_step(ctx_a) must not reset ctx_b's accumulation state."""
    from types import SimpleNamespace
    import dmuon._pool.runtime as pr

    def make_ctx():
        pg = pr.PoolGroup.__new__(pr.PoolGroup)
        pg.accumulate = True
        pg._reduced_param_ids = {1}
        pg._native_reduce_this_step = True
        rt = pr.PoolRuntime.__new__(pr.PoolRuntime)
        rt.state = pr.ACTIVE
        rt.verbose = False
        rt.groups = [pg]
        ctx = SimpleNamespace(_dmuon_pool_runtimes={("k",): rt}, _dmuon_pool_runtime=rt)
        pr._runtimes.add(rt)
        return ctx, rt, pg

    ctx_a, rt_a, pg_a = make_ctx()
    ctx_b, rt_b, pg_b = make_ctx()
    try:
        pr.notify_zero_grad(ctx_a)
        assert pg_a.accumulate is False and pg_a._reduced_param_ids == set() and pg_a._native_reduce_this_step is False
        assert pg_b.accumulate is True and pg_b._reduced_param_ids == {1} and pg_b._native_reduce_this_step is True

        pg_a.accumulate = True
        pr.notify_optimizer_step(ctx_a)
        assert pg_a.accumulate is False
        assert pg_b.accumulate is True
    finally:
        pr._runtimes.discard(rt_a)
        pr._runtimes.discard(rt_b)


def test_on_forward_hook_no_grad_does_not_consume_need_begin():
    """Eval passes under torch.no_grad() must not consume need_begin or call begin_microbatch/mark_layer."""
    from types import SimpleNamespace
    import dmuon._pool.runtime as pr

    calls = {"begin": 0, "mark": 0}

    class FakeExt:
        def begin_microbatch(self):
            calls["begin"] += 1

        def mark_layer(self, layer):
            calls["mark"] += 1

    ext = FakeExt()
    rt = pr.PoolRuntime.__new__(pr.PoolRuntime)
    rt.state = pr.ACTIVE
    rt.need_begin = True
    rt.microbatches = 0
    rt.ext = ext
    pg = pr.PoolGroup.__new__(pr.PoolGroup)
    pg.rt = rt
    pg.signature_layer = 0
    pg.g_used = False
    pg.armed = []
    rt.groups = [pg]
    ctx = SimpleNamespace(_dmuon_pool_runtimes={("k",): rt}, _dmuon_pool_runtime=rt)

    with torch.no_grad():
        pr.on_forward_hook(ctx)
        pg.mark_layer()
    assert rt.need_begin is True
    assert rt.microbatches == 0
    assert calls["begin"] == 0 and calls["mark"] == 0

    pr.on_forward_hook(ctx)
    pg.mark_layer()
    assert rt.need_begin is False
    assert rt.microbatches == 1
    assert calls["begin"] == 1 and calls["mark"] == 1


def test_dispatch_kernel_rejects_unpooled_param():
    """_dispatch_kernel must cleanly return False instead of KeyError if normal_work contains a non-pooled param."""
    from types import SimpleNamespace
    import dmuon._pool.runtime as pr

    pA = SimpleNamespace(is_owner=True)
    pExtra = SimpleNamespace(is_owner=True)
    pg = pr.PoolGroup.__new__(pr.PoolGroup)
    pg.params = [pA]
    pg.goff = {id(pA): 0}
    pg.accumulate = False
    pg._reduced_param_ids = set()
    pg._native_reduce_this_step = False
    pg.rt = SimpleNamespace(stats={"kernel_partial_calls": 0})

    assert pg._dispatch_kernel([pExtra]) is False
    assert pg.rt.stats["kernel_partial_calls"] == 1


def test_dispatch_kernel_divert_preserves_lease_and_releases_prior_divert(monkeypatch):
    """_dispatch_kernel diversion must work with real Tensor pool_g.nbytes, preserve an
    already-held g_lease, and release any prior g_divert instead of leaking it."""
    from types import SimpleNamespace
    import dmuon._pool.runtime as pr
    from dmuon._pool.plan import ALIGN, ByteRing

    class FakeEvent:
        def query(self):
            return True

    class FakeStream:
        def record_event(self):
            return FakeEvent()

        def wait_event(self, _ev):
            pass

    fake_stream = FakeStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: fake_stream)

    pool_g = torch.zeros(4 * ALIGN, dtype=torch.uint8)
    ptr_g = pool_g.data_ptr()

    pA = SimpleNamespace(is_owner=False, _reduced_grad=None, _orig_size=(8,))
    pB = SimpleNamespace(is_owner=False, _reduced_grad=None, _orig_size=(8,))
    grad_a = pool_g[0:16].view(torch.bfloat16)  # slot hit at base=0, goff=0
    grad_b = torch.ones(8, dtype=torch.bfloat16)  # missed slot at base=0, goff=16
    grad_a.record_stream = lambda _s: None
    grad_b.record_stream = lambda _s: None

    # Live steered tensor occupies [ptr_g + 16, ptr_g + 32) so pB's slot is busy.
    tracked = []
    disarmed = []

    class FakeExt:
        def live_ranges(self):
            return [ptr_g + 16, 16]

        def evacuate(self, _lo, _hi):
            return 0

        def range_live(self, _lo, _hi):
            return True

        def track(self, ts):
            tracked.extend(ts)

        def arm(self, pids, flag):
            disarmed.append((list(pids), flag))

    run_calls = []

    class FakePR:
        def run(self, region, base, accumulate, scale):
            run_calls.append((region, base, accumulate, scale))

    copied_tasks = []

    class FakeCopyExec:
        def run(self, tasks, validate=False):
            copied_tasks.extend(tasks)

    ring = ByteRing(base=0, cap=4 * ALIGN)
    lease = ring.acquire_static(0, ALIGN, fake_stream)
    assert lease is not None
    lid, off, _end = lease

    rt = pr.PoolRuntime.__new__(pr.PoolRuntime)
    rt.state = pr.ACTIVE
    rt.ext = FakeExt()
    rt.pr = FakePR()
    rt.pool_g = pool_g
    rt.ptr_g = ptr_g
    rt.g_ring = ring
    rt.g_static = {0: 0}
    rt.microbatches = 1
    rt.stats = {
        "grad_evacuated": 0,
        "grad_busy": 0,
        "grad_diverts": 0,
        "kernel_calls": 0,
        "reduced_params": 0,
        "slot_hits": 0,
        "slot_misses": 0,
        "kernel_partial_calls": 0,
        "kernel_acc_without_grad": 0,
    }

    pg = pr.PoolGroup.__new__(pr.PoolGroup)
    pg.rt = rt
    pg.gidx = 0
    pg.region = 0
    pg.g_bytes = ALIGN
    pg.params = [pA, pB]
    pg.goff = {id(pA): 0, id(pB): 16}
    pg.gbytes = {id(pA): 16, id(pB): 16}
    pg.woff = {id(pA): 0, id(pB): 16}
    pg.pid = {id(pA): 1, id(pB): 2}
    pg.g_lease = lid
    pg.g_start = off
    pg.g_divert = None
    pg.release_event = None
    pg.armed = [1, 2]
    pg.inflight = []
    pg._grads = {id(pA): grad_a, id(pB): grad_b}
    pg.accumulate = False
    pg._reduced_param_ids = set()
    pg._native_reduce_this_step = False
    pg.kernel_scale = 1.0
    pg.group = SimpleNamespace(_comm_dtype=torch.bfloat16, _copy_executor=FakeCopyExec(), _debug_name="g0")
    pg._clear_grad = lambda _p: None

    assert pg._dispatch_kernel([pA, pB]) is True
    # Original g_lease must be preserved (not overwritten/leaked) while g_divert holds the fresh range.
    assert pg.g_lease == lid
    assert pg.g_divert is not None and pg.g_divert >= ALIGN
    assert len(run_calls) == 1 and run_calls[0][1] == pg.g_divert
    # Both params (including former slot hit pA) were copied into the diverted range.
    assert len(copied_tasks) == 2
    assert len(tracked) == 1 and tracked[0] is grad_a
    assert disarmed == [([1, 2], False)]

    # Calling _late_slot a second time when g_divert is already set must release the old divert range.
    old_divert = pg.g_divert
    new_divert = pg._late_slot(fake_stream)
    assert new_divert is not None and new_divert != old_divert
    assert pg.g_divert == new_divert
    assert pg.g_lease == lid
    # Only the new divert range remains in ring.extra (old_divert was moved to ring.retired).
    assert list(ring.extra.keys()) == [new_divert]
    assert any(r0 == old_divert for r0, _r1, _ev in ring.retired)


def test_pre_backward_skips_after_native_fallback_and_on_drain_tracks_inflight():
    """pre_backward must skip leasing/arming when _native_reduce_this_step is set,
    _release_steering_for_native must disarm, and on_drain must track steered inflight tensors."""
    from types import SimpleNamespace
    import dmuon._pool.runtime as pr

    armed_calls = []
    tracked = []

    class FakeExt:
        def arm(self, pids, flag):
            armed_calls.append((list(pids), flag))

        def track(self, ts):
            tracked.extend(ts)

    pool_g = torch.zeros(128, dtype=torch.uint8)
    steered_grad = pool_g[0:16].view(torch.bfloat16)
    other_grad = torch.zeros(8, dtype=torch.bfloat16)

    rt = pr.PoolRuntime.__new__(pr.PoolRuntime)
    rt.state = pr.ACTIVE
    rt.ext = FakeExt()
    rt.pool_g = pool_g
    rt.ptr_g = pool_g.data_ptr()

    pg = pr.PoolGroup.__new__(pr.PoolGroup)
    pg.rt = rt
    pg.group = SimpleNamespace(reduce_grads_enabled=True, replicate_grads_enabled=True, _pool_partial_pending=False)
    pg._native_reduce_this_step = True
    pg.g_lease = None
    pg.g_divert = None
    pg.g_used = False
    pg.g_bytes = 64
    pg.release_event = None
    pg.armed = [10, 11]
    pg.inflight = [steered_grad, other_grad]
    pg._grads = {}

    # pre_backward must return early without touching g_used or leasing.
    pg.pre_backward()
    assert pg.g_used is False and pg.g_lease is None

    # _release_steering_for_native must disarm immediately.
    pg._release_steering_for_native([])
    assert pg.armed == []
    assert armed_calls == [([10, 11], False)]

    # on_drain must track steered tensors in inflight before dropping them.
    pg.on_drain()
    assert pg.inflight == []
    assert len(tracked) == 1 and tracked[0] is steered_grad



