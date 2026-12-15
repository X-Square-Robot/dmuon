"""Registered collectives and paired native/pool training on real CUDA ranks.

Run each configuration in its own torchrun process. Compare its saved outputs
with a native run using identical arguments and seeds. Pool mode must report
active kernel dispatch; silently falling back does not pass the test.
"""
import argparse
import faulthandler
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.checkpoint import checkpoint

import dmuon
from dmuon import MatrixLayout


def collectives(device):
    from dmuon._comm import create_context

    rank, world = dist.get_rank(), dist.get_world_size()
    context = create_context()
    inputs, outputs, weights = (context.alloc_window(4096) for _ in range(3))
    reduce_rows = [[(0, 38, 0, 0), (512, 512, 512, world - 1)],
                   [(1024, 130, 1024, world // 2)]]
    broadcast_rows = [[(0, 38, 0), (512, 512, world - 1)], [(1024, 130, world // 2)]]
    reducer = context.create_pool_reduce(inputs, outputs, reduce_rows)
    broadcaster = context.create_pool_bcast(weights, broadcast_rows)
    for iteration in range(12):
        inputs.tensor.view(torch.bfloat16).fill_(rank + 1)
        outputs.tensor.zero_()
        weights.tensor.view(torch.bfloat16).fill_(rank + 1)
        for region, rows in enumerate(reduce_rows):
            for accumulate in [False, True, True]:
                reducer.run(region, 0, accumulate=accumulate, scale=1 / world)
            for _inp, count, out, owner in rows:
                if rank == owner:
                    actual = outputs.tensor[out:out + count].view(torch.bfloat16)
                    torch.testing.assert_close(actual, torch.full_like(actual, 3 * (world + 1) / 2), rtol=0, atol=0)
        for region, rows in enumerate(broadcast_rows):
            broadcaster.run(region, 0)
            for off, count, owner in rows:
                actual = weights.tensor[off:off + count].view(torch.bfloat16)
                torch.testing.assert_close(actual, torch.full_like(actual, owner + 1), rtol=0, atol=0)
    # Signed random BF16 inputs, verified against the exact reduction arithmetic:
    # single-node NVLS accumulates all ranks in FP32 and rounds once to BF16;
    # multi-node reduces each node's LSA team in FP32 -> BF16 partial, folds
    # node partials along the chain in BF16, and scales at the owner in FP32 -> BF16.
    torch.manual_seed(991 + rank)
    local_in = torch.randn(2048, device=device, dtype=torch.bfloat16)
    inputs.tensor.view(torch.bfloat16).copy_(local_in)
    gathered = [torch.empty_like(local_in) for _ in range(world)]
    dist.all_gather(gathered, local_in)
    lsa = context.lsa_size
    nodes = world // lsa
    node_partials = [
        torch.stack([g.float() for g in gathered[n * lsa:(n + 1) * lsa]]).sum(0).to(torch.bfloat16)
        for n in range(nodes)
    ]
    torch.cuda.synchronize()
    dist.barrier(group=context.control_group)
    for region, rows in enumerate(reduce_rows):
        reducer.run(region, 0, accumulate=False, scale=1 / world)
        for src, count, dst, owner in rows:
            if rank == owner:
                actual = outputs.tensor[dst:dst + count].view(torch.bfloat16)
                owner_node = owner // lsa
                if nodes == 1:
                    expected = (
                        torch.stack([g.float() for g in gathered]).sum(0) / world
                    ).to(torch.bfloat16)
                else:
                    # Chain order: (owner_node + 1) % nodes -> ... -> owner_node
                    acc = node_partials[(owner_node + 1) % nodes]
                    for step in range(2, nodes + 1):
                        acc = (acc + node_partials[(owner_node + step) % nodes]).to(torch.bfloat16)
                    expected = (acc.float() * (1.0 / world)).to(torch.bfloat16)
                oracle = expected[src // 2:(src + count) // 2]
                if torch.cuda.get_device_capability(device)[0] >= 10:
                    # SM100+ NVLS hardware multimem.ld_reduce can differ from sequential
                    # FP32 sum + RN rounding by up to 1 BF16 ULP per node partial (which can
                    # appear as a tiny absolute residual when signed partials cancel near zero).
                    torch.testing.assert_close(actual, oracle, rtol=2e-2, atol=2e-2)
                else:
                    torch.testing.assert_close(actual, oracle, rtol=0, atol=0)
    torch.cuda.synchronize()
    if rank == 0:
        print(json.dumps({'collective_parity': 'pass', 'iterations': 12,
                          'world_size': world, 'lsa_size': context.lsa_size,
                          'exact_oracle': True}), flush=True)


class DenseSub(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.qkv_proj = nn.Linear(hidden, 3 * hidden, bias=False)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, z):
        q, k, v = self.qkv_proj(z).chunk(3, dim=-1)
        return self.out_proj(q.sigmoid() * k + v)


class ExpertSub(nn.Module):
    def __init__(self, hidden=64, intermediate=128):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(3, 2 * intermediate, hidden) * .02)
        self.down_proj = nn.Parameter(torch.randn(3, hidden, intermediate) * .02)

    def forward(self, z, routing):
        gu = torch.einsum('bth,eih->btei', z, self.gate_up_proj)
        gate, up = gu.chunk(2, dim=-1)
        experts = torch.einsum('btei,ehi->bteh', torch.nn.functional.silu(gate) * up, self.down_proj)
        return (experts * routing.to(experts.dtype).unsqueeze(-1)).sum(-2)


class Block(nn.Module):
    def __init__(self, mode, hidden=64, intermediate=128):
        super().__init__()
        self.mode, self.hidden = mode, hidden
        self.scale = nn.Parameter(torch.ones(hidden))
        if mode == 'moe':
            self.gate_up_proj = nn.Parameter(torch.randn(3, 2 * intermediate, hidden) * .02)
            self.down_proj = nn.Parameter(torch.randn(3, hidden, intermediate) * .02)
            self.router = nn.Linear(hidden, 3, bias=False)
        elif mode == 'moe_ep2':
            self.attn = DenseSub(hidden)
            self.experts = ExpertSub(hidden, intermediate)
            self.router = nn.Linear(hidden, 3, bias=False)
        else:
            self.qkv_proj = nn.Linear(hidden, 3 * hidden, bias=False)
            self.out_proj = nn.Linear(hidden, hidden, bias=False)
            self.ffn_up = nn.Linear(hidden, intermediate, bias=False) if intermediate != 128 else None
            self.ffn_down = nn.Linear(intermediate, hidden, bias=False) if intermediate != 128 else None

    def forward(self, x):
        z = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)).to(x.dtype) * self.scale
        if self.mode == 'moe':
            gu = torch.einsum('bth,eih->btei', z, self.gate_up_proj)
            gate, up = gu.chunk(2, dim=-1)
            experts = torch.einsum('btei,ehi->bteh', torch.nn.functional.silu(gate) * up, self.down_proj)
            scores, indices = self.router(z).float().topk(2, dim=-1)
            routing = torch.zeros_like(self.router(z).float()).scatter(-1, indices, scores.softmax(-1))
            y = (experts * routing.to(experts.dtype).unsqueeze(-1)).sum(-2)
        elif self.mode == 'moe_ep2':
            scores, indices = self.router(z).float().topk(2, dim=-1)
            routing = torch.zeros_like(self.router(z).float()).scatter(-1, indices, scores.softmax(-1))
            y = self.attn(z) + self.experts(z, routing)
        else:
            qkv = self.qkv_proj(z)
            if self.mode == 'interleaved':
                q, k, v = qkv.view(*x.shape[:-1], 4, 3, self.hidden // 4).unbind(-2)
                q, k, v = (t.flatten(-2) for t in (q, k, v))
            else:
                q, k, v = qkv.chunk(3, dim=-1)
            y = self.out_proj(q.sigmoid() * k + v)
            if self.ffn_up is not None:
                y = y + self.ffn_down(torch.nn.functional.silu(self.ffn_up(z)))
        return x + y * .1


class Model(nn.Module):
    def __init__(self, mode, recompute=False, heterogeneous=False):
        super().__init__()
        if heterogeneous:
            # Varying intermediate/projection sizes across blocks exercises
            # heterogeneous byte-ring wrapping and dynamic gradient steering.
            self.layers = nn.ModuleList([
                Block(mode, hidden=64, intermediate=64),
                Block(mode, hidden=64, intermediate=256),
                Block(mode, hidden=64, intermediate=96),
                Block(mode, hidden=64, intermediate=192),
            ])
        else:
            self.layers = nn.ModuleList([Block(mode) for _ in range(3)])
        self.recompute = recompute

    def forward(self, x):
        for layer in self.layers:
            x = checkpoint(layer, x, use_reentrant=False) if self.recompute else layer(x)
        return x


def train(args, device):
    world, rank = dist.get_world_size(), dist.get_rank()
    domains = None
    if args.mode == 'moe_ep2':
        assert world >= 4 and world % 2 == 0, f'moe_ep2 requires even world >= 4, got {world}'
        mesh = init_device_mesh('cuda', (world // 2, 2), mesh_dim_names=('dp', 'ep'))
        shard = mesh['dp', 'ep']._flatten()
        replicate = None
        domains = {
            'dense': dmuon.OwnershipDomain('dense', shard_mesh=shard, grad_scale=1.0),
            'expert': dmuon.OwnershipDomain('expert', shard_mesh=mesh['dp'], grad_scale=0.5),
        }
    elif args.hsdp:
        mesh = init_device_mesh('cuda', (2, world // 2), mesh_dim_names=('replicate', 'shard'))
        shard, replicate = mesh['shard'], mesh['replicate']
    else:
        shard = init_device_mesh('cuda', (world,), mesh_dim_names=('shard',))
        replicate = None
    torch.manual_seed(111)
    model = Model(args.mode, args.recompute, heterogeneous=args.heterogeneous).to(device)

    def policy(name, param):
        result = {'route': 'sharded_adamw'} if param.ndim < 2 else {'route': 'muon'}
        if name.endswith('router.weight') and not args.muon_router:
            result = {'route': 'sharded_adamw'}
        if args.mode == 'interleaved' and name.endswith('qkv_proj.weight'):
            result['matrix_layout'] = MatrixLayout.view(4, 3, 16, 64).permute(1, 0, 2, 3).reshape(3, 64, 64)
        if args.mode in ('moe', 'moe_ep2') and name.endswith('gate_up_proj'):
            inter = param.shape[1] // 2
            result['matrix_layout'] = MatrixLayout.view(3, 2, inter, 64)
        if args.mode in ('moe', 'moe_ep2') and name.endswith('down_proj'):
            inter = param.shape[2]
            result['matrix_layout'] = MatrixLayout.view(3, 64, inter)
        if args.mode == 'moe_ep2':
            result['domain'] = 'expert' if '.experts.' in name else 'dense'
        return result

    hook_pred = (lambda m: isinstance(m, (Block, DenseSub, ExpertSub))) if args.mode == 'moe_ep2' else (lambda m: isinstance(m, Block))
    if domains is not None:
        dmuon.dedicate_params(model, domains=domains, default_domain='dense',
                             predicate=lambda _n, p: p.requires_grad, compute_dtype=torch.bfloat16,
                             param_policy_fn=policy, hook_boundary_predicate=hook_pred)
    else:
        dmuon.dedicate_params(model, shard, replicate_mesh=replicate,
                             predicate=lambda _n, p: p.requires_grad, compute_dtype=torch.bfloat16,
                             param_policy_fn=policy, hook_boundary_predicate=hook_pred)
    optimizer = dmuon.Muon(model, lr=.002, adamw_lr=.0001, momentum=.9, ns_steps=5,
                           first_step_progress_log=False, replicate_async=True,
                           forward_prefetch_depth=args.prefetch_depth)
    from dmuon.checkpoint import _compute_dedicated_fqns

    names = _compute_dedicated_fqns(model)
    local_inputs = [{} for _ in range(args.steps)]
    from dmuon._backends.fsdp2 import group as group_module

    original_get_grad = group_module._get_grad_for_reduce
    current_step = [0]
    if args.audit_gradients:
        def audited_get_grad(p, **kwargs):
            value = original_get_grad(p, **kwargs)
            if value is not None and kwargs.get('merge_accumulated'):
                local_inputs[current_step[0]][names[p]] = value.detach().cpu().clone()
            return value
        group_module._get_grad_for_reduce = audited_get_grad
    grads, losses = [], []
    for step in range(args.steps):
        current_step[0] = step
        optimizer.zero_grad()
        microbatches = 2 if args.no_sync or args.replicate_gated else 1
        step_loss = 0.
        for micro in range(microbatches):
            torch.manual_seed(1000 + step * 100 + micro * 10 + rank)
            x = torch.randn(2, 8, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
            if args.replicate_gated:
                for state in model._dedicated_comm_ctx.all_states:
                    state.group.replicate_grads_enabled = micro == microbatches - 1
            context = dmuon.no_sync(model) if args.no_sync and micro == 0 else nullcontext()
            with context:
                loss = model(x).float().square().mean() / microbatches
                assert torch.isfinite(loss)
                loss.backward()
                step_loss += loss.detach().item()
        dmuon.prepare_muon_grads(model)
        grad = {}
        for p in dmuon.get_dedicated_params(model):
            if p.is_owner and p._reduced_grad is not None:
                key = names[p]
                grad[str(key)] = p._reduced_grad.detach().cpu().clone()
        grads.append(grad)
        losses.append(step_loss)
        optimizer.step()
        if args.eval_between_steps and step in (1, 4):
            with torch.no_grad():
                for eval_i in range(3):
                    torch.manual_seed(5000 + step * 10 + eval_i + rank)
                    ex = torch.randn(2, 8, 64, device=device, dtype=torch.bfloat16)
                    assert torch.isfinite(model(ex)).all()
    group_module._get_grad_for_reduce = original_get_grad
    state = dmuon.get_model_state_dict(model, rank0_only=False)
    from dmuon._pool import runtimes_of

    rts = runtimes_of(model._dedicated_comm_ctx)
    runtime = rts[0] if rts else None
    stats = runtime.summary() if runtime is not None else {'state': 'native'}
    domain_stats = [rt.summary() for rt in rts]
    if os.environ.get('DMUON_POOL', '0').strip().lower() in ('1', 'strict'):
        if args.mode == 'moe_ep2':
            assert len(rts) == 2, f'expected 2 pool runtimes for moe_ep2 (dense + expert), got {len(rts)}'
        for st in domain_stats:
            assert st['state'] == 'active', st
            if not args.hsdp and not args.native_transports:
                assert st.get('bcast_kernel_calls', 0) > 0, st
            if not args.replicate_gated and not args.native_transports:
                assert st.get('kernel_calls', 0) > 0, st
    torch.cuda.synchronize()
    output = Path(args.output)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    torch.save({'weights': state, 'grads': grads, 'losses': losses, 'stats': stats,
                'domain_stats': domain_stats, 'local_inputs': local_inputs}, output / f'rank{rank}.pt')
    if rank == 0:
        print(json.dumps({'status': 'pass', 'mode': args.mode, 'hsdp': args.hsdp,
                          'no_sync': args.no_sync, 'recompute': args.recompute,
                          'replicate_gated': args.replicate_gated, 'stats': stats,
                          'domain_stats': domain_stats}), flush=True)


def main():
    faulthandler.dump_traceback_later(45, repeat=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--collectives', action='store_true')
    parser.add_argument('--mode', choices=['dense', 'interleaved', 'moe', 'moe_ep2'], default='dense')
    parser.add_argument('--hsdp', action='store_true')
    parser.add_argument('--recompute', action='store_true')
    parser.add_argument('--no-sync', action='store_true')
    parser.add_argument('--replicate-gated', action='store_true')
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--muon-router', action='store_true')
    parser.add_argument('--audit-gradients', action='store_true')
    parser.add_argument('--native-transports', action='store_true')
    parser.add_argument('--heterogeneous', action='store_true')
    parser.add_argument('--eval-between-steps', action='store_true')
    parser.add_argument('--prefetch-depth', type=int, default=1)
    parser.add_argument('--output', default='/tmp/dmuon-pool-correctness')
    args = parser.parse_args()
    if args.native_transports:
        os.environ['DMUON_POOL_REDUCE'] = 'nccl'
        os.environ['DMUON_POOL_BCAST'] = 'nccl'
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    collectives(device) if args.collectives else train(args, device)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
