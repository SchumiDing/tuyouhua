"""From-scratch course race with owner-sharded trigram memory."""
import argparse
from contextlib import nullcontext
import gc
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import time

from model.e053 import network as net
from model.e053.config import CONFIG, build_model
import torch
import torch.distributed as dist
from .data import plan_trigram_route, training_loader
from .memory import LocalRows, RoutedRows, RowRMS, RowShard
from lr_scheduler.e053 import TRAINING_STAGES, candidate_width

ROWS = CONFIG["trigram_rows"]
DIM = CONFIG["trigram_dim"]
VOCAB = CONFIG["vocab_size"]
BASELINE = os.environ.get("E053_BASELINE", "0") == "1"
DATA_PIPELINE = os.environ.get("E053_DATA_PIPELINE", "default")
ENGRAM_UPDATE = os.environ.get("E053_ENGRAM_UPDATE", "default")
FUSE_OWNER = ENGRAM_UPDATE != "default"
EARLY_ENGRAM = os.environ.get("E053_ENGRAM_EARLY", "0") == "1"
INDEX32 = os.environ.get("E053_ENGRAM_INT32", "0") == "1"
ROUTE_TIMING = os.environ.get("E053_ENGRAM_TIMING", "0") == "1"
FUSE_CLIENT = os.environ.get("E053_ENGRAM_CLIENT", "0") == "1"
ASYNC_METRICS = os.environ.get("E053_ASYNC_METRICS", "0") == "1"
ROUTED_TRIGRAMS = DATA_PIPELINE in ("routed", "routed-gradients", "routed-async")
COALESCE_TRIGRAMS = DATA_PIPELINE in ("routed-gradients", "routed-async")
PREFETCH = DATA_PIPELINE != "default" or (not BASELINE and os.environ.get("E053_PREFETCH", "1") == "1")
PACKED_TRIGRAMS = PREFETCH and net.world_size == 1 and os.environ.get("E053_PACKED_TRIGRAM", "1") == "1"
FUSED_ROWS = (
    not BASELINE and os.environ.get("E053_FUSED_ROWS", "1") == "1"
    and find_spec("cutlass") is not None
)


def profile_range(name, active):
    return torch.profiler.record_function(name) if active else nullcontext()


def trigram(shard, ids, training):
    x = ids.long()
    previous = x.roll(1)
    before = x.roll(2)
    position = torch.arange(x.numel(), device=x.device)
    within = position >= 2 if training else position.remainder(2048) >= 2
    valid = within & x.ne(50256) & previous.ne(50256) & before.ne(50256)
    keys = ((before * 130363 + previous) * 65537 + x).remainder(ROWS)
    return shard(keys, valid)


def routed_trigram(shard, n, route):
    ids, positions, inverse, *gradient_route = route.packed.split(route.sizes)
    client_groups = gradient_route.pop(0) if FUSE_CLIENT else None
    return shard.prepacked(n, ids, positions, inverse, route.send, route.recv, *gradient_route,
                           fuse_owner=FUSE_OWNER, client_groups=client_groups, early=EARLY_ENGRAM)


def reference_rank_micro(rank, micro):
    # Keep each of the original two-rank candidate permutations.
    return divmod(micro * net.world_size + rank, 2)


class HeadSampler:
    def __init__(self, padded_vocab, device, rank):
        self.padded_vocab = padded_vocab
        self.order = torch.arange(VOCAB, device=device, dtype=torch.int32) * 20011 % VOCAB
        self.rank = rank

    @torch.no_grad()
    def select(self, labels, width, step, micro, overflow=None):
        if not width or overflow is True:
            return None, labels
        # Deterministic priority permutation. Positive classes have strictly higher priority.
        ref_micro, ref_rank = reference_rank_micro(self.rank, micro)
        priority = (self.order + 9973*step + 3191*ref_micro + 1877*ref_rank).remainder(VOCAB)
        priority.scatter_(0, labels, VOCAB)
        chosen = priority.topk(width, sorted=False).indices
        if overflow is None and (priority == VOCAB).sum().item() > width:
            return None, labels
        inverse = labels.new_empty(VOCAB)
        inverse[chosen] = torch.arange(width, device=labels.device)
        return chosen, inverse[labels]


def make_model():
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    model = build_model(CONFIG, max(49152, max(s.batch_size for s in TRAINING_STAGES) // 4)).to(net.device)
    for m in model.modules():
        if isinstance(m, (torch.nn.Embedding, torch.nn.Linear)):
            m.weight.data = m.weight.data.bfloat16()
    banks = ['attn_gate_bank', 've_gate_bank', 'attn_bank', 'mlp_bank']
    if net.SPLIT_BANKS:
        banks += ['attn_bank_tail', 'mlp_bank_tail']
    for name in banks:
        p = getattr(model, name)
        p.data = p.data.bfloat16()
    if net.world_size > 1:
        for p in model.parameters():
            dist.broadcast(p.detach(), 0)
    if not BASELINE and net.world_size == 1:
        shard = LocalRows(ROWS, DIM, net.device, fused=FUSED_ROWS)
    else:
        shard_cls = RoutedRows if ROUTED_TRIGRAMS else RowShard
        shard = shard_cls(ROWS, DIM, dist.group.WORLD, net.device, 701)
        with torch.no_grad():
            shard.weight.zero_()
    if EARLY_ENGRAM:
        from model.e053.overlap import bind_engram

        bind_engram(model.overlap_id, shard)
    if os.environ.get("COMPILE", "1") == "1":
        if net.STAGED_BACKWARD:
            model.compile_stages()
        else:
            model.compile(dynamic=False, fullgraph=True)
    return model, shard


def warm_shapes(checks):
    """Compile with disposable weights and synthetic token IDs; use no dataset split."""
    model, shard = make_model()
    manager = net.TrainingManager(model)
    schedule = net.training_schedule
    sampler = HeadSampler(model.vocab_size, net.device, net.rank)
    rows = RowRMS(shard, fused=FUSED_ROWS, steps=schedule.total_steps, fuse_owner=FUSE_OWNER)
    if FUSE_OWNER or FUSE_CLIENT:
        import numpy as np

        rng = np.random.default_rng(42)
    boundaries = [a for a,_ in schedule.boundaries]
    events = sorted(set(boundaries + [1, int(schedule.scheduled_iterations * .50)] +
                        [min(s-1, schedule.total_steps-1) for s in checks]))
    for i in events:
        manager.advance_schedule(i)
        def synthetic(n, evaluation):
            route = None
            if not evaluation and (FUSE_OWNER or FUSE_CLIENT):
                tokens = rng.integers(0, 4096, (4, n + 1), dtype=np.int32)
                tokens[:, ::512] = 50256
                ids = torch.from_numpy(tokens[net.rank]).to(device=net.device, dtype=torch.int64)
                route = plan_trigram_route(tokens[:, :n], ROWS, net.rank, coalesce=COALESCE_TRIGRAMS,
                                           fuse_owner=FUSE_OWNER, fuse_client=FUSE_CLIENT, index32=INDEX32)
                route = route._replace(packed=route.packed.to(net.device))
            else:
                ids = torch.randint(0, 4096, (n+1,), device=net.device)
                ids[::512] = 50256
            x, y = ids[:-1].int(), ids[1:].clone()
            cap = net.next_multiple_of_n(n//100 + 64, n=128)
            cu = torch.full((cap,), n, dtype=torch.int32, device=net.device)
            offsets = torch.arange(0,n,512,dtype=torch.int32,device=net.device)
            cu[:len(offsets)] = offsets
            bi = net.get_bigram_hash(x)
            phrase = routed_trigram(shard, n, route) if route is not None else trigram(shard, x, not evaluation)
            return x,y,cu,bi,phrase

        size = manager.batch_size // (net.world_size * net.grad_accum_steps)
        x,y,cu,bi,phrase = synthetic(size, False)
        candidates, labels = sampler.select(y,candidate_width(i,schedule),i,0)
        loss = model(x,labels,cu,bi,manager.get_forward_args(),phrase,candidates)
        (loss * net.grad_scale).backward()
        manager.step_optimizers(i)
        rows.step(.09)
        model.zero_grad(set_to_none=True)
        if i+1 in checks:
            if i+1 == schedule.total_steps:
                manager.advance_schedule(i+1)
                manager.apply_final_ws_ext()
            model.eval()
            with torch.no_grad():
                x,y,cu,bi,phrase = synthetic(net.args.val_batch_size//net.world_size, True)
                model(x,y,cu,bi,manager.get_forward_args(),phrase)
            model.train()
        torch.cuda.synchronize()
        if net.rank == 0:
            print(f'compiled synthetic shape for step {i+1}',flush=True)


def replay_batches():
    """Independently index the exact contiguous validation prefix from the raw file."""
    import hashlib
    import numpy as np
    path = Path(net.args.val_files)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    assert digest == "5b95c8e0966f0861685b307b23dc5ae42b228ef74b28cb499784ae021f201640"
    values = np.memmap(path, mode="r", offset=1024, dtype="<u2")
    global_batch = net.args.val_batch_size
    local = global_batch // net.world_size
    for start in range(0, net.args.val_tokens, global_batch):
        first = start + net.rank * local
        seq = torch.from_numpy(values[first:first+local+1].astype(np.int64)).to(net.device)
        x = seq[:-1].int()
        offsets = torch.unique(torch.cat((torch.where(x == 50256)[0], torch.arange(0, local, 2048, device=x.device)))).int()
        cu = torch.full((net.next_multiple_of_n(local//100+64,n=128),),local,dtype=torch.int32,device=x.device)
        cu[1:len(offsets)+1] = offsets
        cu[0] = 0
        bi = net.get_bigram_hash(x)
        bi[x == 50256] = net.args.bigram_vocab_size-1
        bi[::2048] = net.args.bigram_vocab_size-1
        yield x,seq[1:].clone(),cu,bi


@torch.no_grad()
def evaluate(model, shard, manager, independent=False):
    model.eval()
    total = net.args.val_tokens
    batch = net.args.val_batch_size
    assert total % batch == 0
    data = replay_batches() if independent else net.distributed_data_generator(net.args.val_files, batch, -1, align_to_bos=False)
    sum_loss = torch.zeros((), dtype=torch.float64, device=net.device)
    seen = 0
    for _ in range(total // batch):
        x, y, cu, bi = next(data)
        loss = model(x, y, cu, bi, manager.get_forward_args(), trigram(shard, x, False))
        sum_loss += loss.double() * y.numel()
        seen += y.numel()
    assert seen * net.world_size == total
    dist.all_reduce(sum_loss)
    model.train()
    return sum_loss.item() / total


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--checks', default='1400,1490,1555')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--profile-step', type=int)
    parser.add_argument("--pair", type=Path)
    parser.add_argument("--validator", action="store_true")
    parser.add_argument("--target-loss", type=float, default=3.28)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--pending-checkpoints", type=int, default=2)
    parser.add_argument("--keep-checkpoints", type=int, default=0)
    parser.add_argument("--validation-timeout", type=float, default=7200)
    parser.add_argument("--validation-tokens", type=int)
    args = parser.parse_args()
    directory = args.directory
    setup = time.perf_counter()
    schedule = net.training_schedule
    ending = min((25 if args.benchmark else args.steps) or schedule.total_steps, schedule.total_steps)
    checks = set() if args.benchmark or args.pair else {s for s in map(int, args.checks.split(',')) if 0 < s <= ending} | {ending}
    if args.pair:
        from .async_checkpoint import AsyncCheckpoints, read_json, validate_loop, write_json

        if args.validation_tokens is not None:
            net.args.val_tokens = args.validation_tokens
        if args.validator:
            trainer = read_json(args.pair / "trainer.json")
            if Path(net.args.val_files).resolve() != Path(trainer["val_file"]):
                raise RuntimeError("Validator dataset differs from the trainer's validation split")
            model, shard = make_model()
            manager = net.TrainingManager(model)
            validate_loop(args.pair, trainer, model, shard, manager, schedule, evaluate, args)
            return
        if net.rank == 0:
            write_json(args.pair / "trainer.json", dict(
                master_addr=os.environ["MASTER_ADDR"],
                master_port=int(os.environ["MASTER_PORT"]), gpus=net.world_size,
                main_steps=schedule.scheduled_iterations, data=str(Path(net.args.data_path).resolve()),
                val_file=str(Path(net.args.val_files).resolve()),
                validation_tokens=net.args.val_tokens, target_loss=args.target_loss,
            ))
    if not args.pair and not args.verify and not args.steps and not args.benchmark:
        warm_shapes(checks)
        gc.collect()
        torch.cuda.empty_cache()
        # Fresh parameters, optimizer, row states, RNG, and training loader for the timed run.
    model, shard = make_model()
    count = sum(p.numel() for p in model.parameters()) + ROWS * DIM
    assert 500_000_000 < count < 2_000_000_000
    manager = net.TrainingManager(model)
    row_opt = RowRMS(shard, fused=FUSED_ROWS, steps=schedule.total_steps, fuse_owner=FUSE_OWNER)
    row_stream = torch.cuda.Stream(device=net.device) if ENGRAM_UPDATE == "fused-overlap" else None
    checkpoints = (AsyncCheckpoints(args.pair, net.device, args.checkpoint_every,
                                    args.pending_checkpoints, args.validation_timeout) if args.pair else None)
    def log(s):
        if net.rank == 0:
            print(s, flush=True)
    meta = dict(parameters=count, gpus=net.world_size, gpu=torch.cuda.get_device_name(), seed=42,
                validation_tokens=0 if args.benchmark else net.args.val_tokens, vocab=VOCAB, trigram_rows=ROWS,
                trigram_dim=DIM, data=str(Path(net.args.data_path).resolve()), init='random',
                train_files=net.args.train_files, val_file=net.args.val_files,
                setup_seconds=time.perf_counter()-setup, sample_cutoff_steps=int(schedule.scheduled_iterations*.50),
                baseline=BASELINE, prefetch=PREFETCH, packed_trigram=PACKED_TRIGRAMS, fused_rows=FUSED_ROWS, batched_muon=net.BATCHED_MUON,
                bucket_replicated=net.BUCKET_REPLICATED, overlap=net.OVERLAP, data_pipeline=DATA_PIPELINE,
                async_metrics=ASYNC_METRICS, engram_update=ENGRAM_UPDATE, engram_client=FUSE_CLIENT,
                engram_early=EARLY_ENGRAM, engram_int32=INDEX32, engram_timing=ROUTE_TIMING,
                fp8_transpose=not BASELINE and os.environ.get("E053_TRANSPOSE") == "1",
                fp8_mlp=net.mlp_linear is not None, fp8_attention=net.attn_linear is not torch.nn.functional.linear,
                benchmark=args.benchmark, compiled=os.environ.get("COMPILE","1")=="1", flash_attention=int(os.environ.get("E051_FA","3")),
                ema_start_fraction=.72, ema_every=4, ema_decay=.90, main_steps=schedule.scheduled_iterations, accumulation=net.grad_accum_steps)
    log(meta)
    if args.verify:
        receipt = json.loads((directory/'summary.json').read_text())
        step = receipt['step']
        model.load_state_dict(torch.load(directory/'model.pt', map_location=net.device, weights_only=True))
        with torch.no_grad():
            shard.weight.copy_(torch.load(directory/f'rows-{net.rank}.pt', map_location='cpu', weights_only=True))
        for s in sorted({a for a, _ in schedule.boundaries if a < step} | {step-1}):
            manager.advance_schedule(s)
        if step == schedule.total_steps:
            manager.advance_schedule(step)
            manager.apply_final_ws_ext()
        result = evaluate(model, shard, manager, independent=True)
        assert abs(result-receipt['val_loss']) < 1e-5, (result, receipt)
        if net.rank == 0:
            (directory/'verification.json').write_text(json.dumps(dict(step=step, val_loss=result, targets=net.args.val_tokens)))
        log(f'checkpoint verification: {result:.9f}')
        return
    if net.rank == 0:
        directory.mkdir(exist_ok=True, parents=True)
        (directory/'manifest.json').write_text(json.dumps(meta, indent=2))
    if PREFETCH:
        train_data = training_loader(net.args.data_path, schedule, net.rank, net.world_size, ending,
                                     net.device, rows=ROWS if PACKED_TRIGRAMS or ROUTED_TRIGRAMS else None,
                                     route=ROUTED_TRIGRAMS, coalesce=COALESCE_TRIGRAMS,
                                     async_transfer=DATA_PIPELINE == "routed-async",
                                     fuse_owner=FUSE_OWNER, fuse_client=FUSE_CLIENT, index32=INDEX32)
    else:
        train_data = net.distributed_data_generator(
            net.args.train_files, TRAINING_STAGES[0].batch_size, 896,
            grad_accum_steps=net.grad_accum_steps,
        )
    dist.barrier()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    previous = start
    timings = []
    tokens = 0
    averaged = {}
    named = dict(model.named_parameters())
    sampler = HeadSampler(model.vocab_size, net.device, net.rank)
    pending = None
    route_timing = None
    if ROUTE_TIMING:
        from .route_timing import Timing

        route_timing = shard.timing = Timing()
    if ASYNC_METRICS:
        host_losses = [torch.empty((), dtype=torch.float32, pin_memory=True) for _ in range(2)]
        metric_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        first_event = torch.cuda.Event(enable_timing=True)
        first_event.record()
        previous_event = first_event

    def emit(step, step_tokens, train_loss, elapsed, step_seconds):
        if not math.isfinite(train_loss):
            raise FloatingPointError((step - 1, train_loss))
        timings.append(dict(step=step, seconds=step_seconds, loss=train_loss, tokens=step_tokens))
        log(f'step:{step}/{ending} train_loss:{train_loss:.8f} train_tokens:{step_tokens} '
            f'seconds:{elapsed:.4f} step_seconds:{step_seconds:.4f}')

    def finish_pending():
        nonlocal pending, previous_event
        step, step_tokens, slot = pending
        ready = metric_events[slot]
        ready.synchronize()
        emit(step, step_tokens, host_losses[slot].item(),
             first_event.elapsed_time(ready) / 1000, previous_event.elapsed_time(ready) / 1000)
        previous_event = ready
        pending = None

    for index in range(ending):
        if checkpoints is not None and checkpoints.before_step(index + 1):
            if pending is not None:
                finish_pending()
            break
        profiling = index + 1 == args.profile_step
        if profiling:
            profile = torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
            ])
            profile.__enter__()
        if route_timing is not None:
            route_timing.start(index + 1)
        manager.advance_schedule(index)
        vals = torch.zeros((), device=net.device)
        if PREFETCH:
            if route_timing is not None:
                route_timing.mark("input_request")
            packed, overflow, row_keys = next(train_data)
            if route_timing is not None:
                route_timing.mark("inputs_ready")
            n = manager.batch_size // 4
        for micro in range(net.grad_accum_steps):
            if PREFETCH:
                buf = packed[micro]
                x, y, cu = buf[:n], buf[1:n+1].long(), buf[n+1:]
                bi = net.get_bigram_hash(x)
                bi.masked_fill_(x == net.BOS_ID, net.args.bigram_vocab_size - 1)
            else:
                param = manager.train_loader_send_args if micro == 0 else None
                x, y, cu, bi = train_data.send(param)
            # Candidates only affect training; both validation and replay use all active logits.
            width = candidate_width(index, schedule)
            candidates, labels = sampler.select(y, width, index, micro, overflow[micro] if PREFETCH else None)
            if ROUTED_TRIGRAMS:
                phrase = routed_trigram(shard, n, row_keys)
            elif PACKED_TRIGRAMS:
                phrase = shard.prepacked(n, row_keys[micro])
            else:
                phrase = trigram(shard, x, True)
            loss = model(x, labels, cu, bi, manager.get_forward_args(), phrase, candidates)
            if route_timing is not None:
                route_timing.mark("bwd_enter")
            (loss * net.grad_scale).backward()
            if route_timing is not None:
                route_timing.mark("bwd_return")
            vals += loss.detach() / (net.grad_accum_steps * y.numel())
            tokens += y.numel() * net.world_size
        if pending is not None:
            # The next forward/backward can be enqueued, but no later update can
            # pass a nonfinite loss from the preceding step.
            finish_pending()
        row_lr = .09 * schedule.get_lr(index)
        if row_stream is not None:
            main_stream = torch.cuda.current_stream(net.device)
            row_stream.wait_stream(main_stream)
            with torch.cuda.stream(row_stream), profile_range("engram.row_update", profiling):
                row_opt.step(row_lr)
        manager.step_optimizers(index, profile=profiling)
        if row_stream is None:
            with profile_range("engram.row_update", profiling):
                row_opt.step(row_lr)
        else:
            main_stream.wait_stream(row_stream)
        if index >= int(schedule.scheduled_iterations * .72) and (index+1)%4 == 0:
            if averaged:
                torch._foreach_lerp_(list(averaged.values()), [p.detach().float() for p in named.values()], .10)
            else:
                averaged = {name:p.detach().float().clone() for name,p in named.items()}
        if net.world_size > 1:
            dist.all_reduce(vals, op=dist.ReduceOp.AVG)
        step = index + 1
        if route_timing is not None:
            route_timing.mark("step_end")
        if ASYNC_METRICS:
            slot = index % 2
            host_losses[slot].copy_(vals, non_blocking=True)
            metric_events[slot].record()
            pending = (step, tokens, slot)
        else:
            train_loss = vals.item()
        if profiling:
            profile.__exit__(None, None, None)
            profile.export_chrome_trace(str(directory / f"trace-step-{step}-rank-{net.rank}.json"))
        if ASYNC_METRICS:
            if step in checks or step == ending:
                finish_pending()
        else:
            now = time.perf_counter()
            emit(step, tokens, train_loss, now - start, now - previous)
            previous = now
        if checkpoints is not None:
            checkpoints.save(step, tokens, model, shard, averaged, final=step == ending)
            continue
        if step not in checks:
            continue
        if step == schedule.total_steps:
            manager.advance_schedule(step)
            manager.apply_final_ws_ext()
        val_start = time.perf_counter()
        originals = {}
        if averaged:
            for name,param in named.items():
                originals[name] = param.data
                param.data = averaged[name].to(param.dtype)
        result = evaluate(model, shard, manager)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        record = dict(step=step, train_tokens=tokens, val_loss=result, wall_clock_seconds=elapsed,
                      validation_tokens=net.args.val_tokens, parameters=count, validation_seconds=time.perf_counter()-val_start,
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        log(f'validation_step:{step}/{ending} val_loss:{result:.9f} wall_clock_seconds:{elapsed:.4f}')
        if net.rank == 0:
            with (directory/'validations.jsonl').open('a') as out:
                print(json.dumps(record), file=out)
        if result < 3.28 or step == ending:
            if result < 3.28:
                torch.save(shard.weight.detach().cpu(), directory/f'rows-{net.rank}.pt')
                if net.rank == 0:
                    torch.save(model.state_dict(), directory/'model.pt')
            dist.barrier()
            if net.rank == 0:
                (directory/'summary.json').write_text(json.dumps(record, indent=2))
            break
        for name, original in originals.items():
            named[name].data = original
        previous = time.perf_counter()
        if ASYNC_METRICS:
            previous_event = torch.cuda.Event(enable_timing=True)
            previous_event.record()
    if checkpoints is not None:
        checkpoints.finish()
    if route_timing is not None:
        route_timing.save(directory / f"engram-timing-rank-{net.rank}.json")
    if args.benchmark:
        import statistics

        peak = torch.tensor(torch.cuda.max_memory_allocated(), device=net.device)
        if net.world_size > 1:
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if net.rank == 0:
            steady = [t["seconds"] for t in timings[5:] if t["step"] != args.profile_step]
            summary = dict(steps=ending, train_tokens=tokens, gpu=meta["gpu"], gpus=net.world_size,
                           peak_allocated_gib=peak.item() / 2**30,
                           median_step_seconds=statistics.median(steady), timings=timings)
            (directory / "benchmark.json").write_text(json.dumps(summary, indent=2))

if __name__ == '__main__':
    try:
        main()
    finally:
        dist.destroy_process_group()
