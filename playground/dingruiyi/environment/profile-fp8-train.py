"""Profile one real training step without changing the running training script.

The original training source is instrumented in memory; its SHA256 is saved with
the trace. Set --profile-common-loss to compare a BF16 chunked output head with
the same cross-entropy and recomputation policy used by the current FP8 head.
"""
import hashlib
import json
import sys
import threading
from pathlib import Path
from types import MethodType

ROOT = Path(__file__).resolve().parents[3]


def common_bf16_forward(model, input_ids, labels):
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    hidden = model.model(input_ids=input_ids).last_hidden_state
    hidden, labels = hidden.reshape(-1, hidden.size(-1)), labels.reshape(-1)
    loss = hidden.new_zeros((), dtype=torch.float32)
    weight = model.lm_head.weight
    vocab = weight.shape[0]
    hidden_padding, vocab_padding = (-weight.shape[1]) % 16, (-vocab) % 16
    padded_weight = F.pad(weight, (0, hidden_padding, 0, vocab_padding)) if hidden_padding or vocab_padding else weight

    def chunk_loss(x, y, w):
        with torch.profiler.record_function('profile.output_head.chunk'):
            if torch.is_autocast_enabled():
                x = x.to(torch.get_autocast_gpu_dtype())
            rows = x.shape[0]
            padding = (-rows) % 16
            if padding or hidden_padding:
                x = F.pad(x, (0, hidden_padding, 0, padding))
            logits = F.linear(x, w)[:rows, :vocab]
            return F.cross_entropy(logits.float(), y, ignore_index=-100, reduction='sum')

    for start in range(0, hidden.shape[0], model.fp8_loss_chunk_size):
        end = start + model.fp8_loss_chunk_size
        loss = loss + checkpoint(chunk_loss, hidden[start:end], labels[start:end], padded_weight, use_reentrant=False)
    return loss / (labels != -100).sum().clamp_min(1)


def prepare_profile_model(model, args):
    if args.profile_fused_backbone:
        from model.kernel.qwen3_bf16 import enable_fused_backbone

        enable_fused_backbone(model.model)
    if args.profile_common_loss and not args.fp8:
        model.fp8_loss_chunk_size = args.fp8_loss_chunk_size
        model.forward = MethodType(common_bf16_forward, model)
    return model


def instrument_deepgemm(model, torch, cleanup):
    import functools
    from model.kernel import fp8_block128_deepgemm as kernels

    state = threading.local()
    linear = kernels._BlockLinear
    vocab = model.lm_head.weight.shape[0]
    old_fwd, old_bwd = linear.forward, linear.backward

    def forward(ctx, x, weight, packed):
        return scoped_linear('forward', 'head' if weight.shape[0] == vocab else 'body',
                             old_fwd, ctx, x, weight, packed)

    def backward(ctx, grad):
        return scoped_linear('backward', 'head' if ctx.weight_shape[0] == vocab else 'body',
                             old_bwd, ctx, grad)

    def scoped_linear(stage, part, fn, *args):
        previous = getattr(state, 'stage', None)
        state.stage = stage
        try:
            with torch.profiler.record_function(f'profile.fp8.{part}.{stage}'):
                return fn(*args)
        finally:
            state.stage = previous

    def wrap(name, label):
        fn = getattr(kernels, name)

        @functools.wraps(fn)
        def measured(*args, **kwargs):
            with torch.profiler.record_function(label(*args, **kwargs)):
                return fn(*args, **kwargs)

        setattr(kernels, name, measured)
        cleanup.append(lambda: setattr(kernels, name, fn))

    def gemm_label(a, b, sa, sb, out):
        stage = getattr(state, 'stage', None)
        direction = 'forward' if stage == 'forward' else (
            'grad_weight' if out.dtype == torch.float32 else 'grad_input')
        return f'profile.fp8.mm.{direction}'

    wrap('quantize', lambda *a, **kw: 'profile.fp8.quantize')
    wrap('_gemm', gemm_label)
    wrap('weight_gradient', lambda *a, **kw: 'profile.fp8.weight_gradient_total')
    linear.forward, linear.backward = staticmethod(forward), staticmethod(backward)

    def restore():
        linear.forward, linear.backward = staticmethod(old_fwd), staticmethod(old_bwd)

    cleanup.append(restore)


def start_profile(ddp, args):
    import functools
    import torch

    model = ddp.module if isinstance(ddp, torch.nn.parallel.DistributedDataParallel) else ddp
    cleanup = []
    original_body = model.model.forward

    @functools.wraps(original_body)
    def body(*a, **kw):
        with torch.profiler.record_function('profile.model_body.forward'):
            return original_body(*a, **kw)

    model.model.forward = body
    cleanup.append(lambda: setattr(model.model, 'forward', original_body))
    if args.fp8:
        import fp8

        original_checkpoint = fp8.checkpoint

        def checkpoint(function, *a, **kw):
            @functools.wraps(function)
            def chunk(*inner):
                with torch.profiler.record_function('profile.output_head.chunk'):
                    return function(*inner)
            return original_checkpoint(chunk, *a, **kw)

        fp8.checkpoint = checkpoint
        cleanup.append(lambda: setattr(fp8, 'checkpoint', original_checkpoint))
    if args.fp8 and getattr(args, 'fp8_backend', 'torchao').startswith('deepgemm-block128'):
        instrument_deepgemm(model, torch, cleanup)
    elif args.fp8:
        import torchao.float8.float8_linear as linear

        state = threading.local()
        cls = linear.matmul_with_hp_or_float8_args
        old_fwd, old_bwd = cls.forward, cls.backward
        old_quantize, old_torch = linear.hp_tensor_to_float8_dynamic, linear.torch

        def quantize(*a, **kw):
            with torch.profiler.record_function('profile.fp8.quantize'):
                return old_quantize(*a, **kw)

        class TorchProxy:
            def __getattr__(self, name):
                return getattr(old_torch, name)

            def mm(self, *a, **kw):
                mode = getattr(state, 'mode', 'other')
                index = getattr(state, 'mm_index', 0)
                state.mm_index = index + 1
                name = ('forward' if mode == 'forward' else
                        ('grad_input' if mode == 'backward' and index == 0 else
                         'grad_weight' if mode == 'backward' and index == 1 else 'other'))
                with torch.profiler.record_function('profile.fp8.mm.' + name):
                    return old_torch.mm(*a, **kw)

        def wrapped_forward(*a, **kw):
            state.mode, state.mm_index = 'forward', 0
            try:
                return old_fwd(*a, **kw)
            finally:
                state.mode = 'other'

        def wrapped_backward(*a, **kw):
            state.mode, state.mm_index = 'backward', 0
            try:
                return old_bwd(*a, **kw)
            finally:
                state.mode = 'other'

        cls.forward, cls.backward = staticmethod(wrapped_forward), staticmethod(wrapped_backward)
        linear.hp_tensor_to_float8_dynamic, linear.torch = quantize, TorchProxy()

        def restore_linear():
            cls.forward, cls.backward = staticmethod(old_fwd), staticmethod(old_bwd)
            linear.hp_tensor_to_float8_dynamic, linear.torch = old_quantize, old_torch

        cleanup.append(restore_linear)
    profiler = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False, profile_memory=False, with_stack=False,
    )
    profiler.start()
    return profiler, cleanup


def finish_profile(profiler, cleanup, args):
    import torch
    torch.cuda.synchronize()
    profiler.stop()
    for restore in reversed(cleanup):
        restore()
    out = Path(args.profile_output)
    out.mkdir(parents=True, exist_ok=True)
    profiler.export_chrome_trace(str(out / 'trace.json'))
    averages = profiler.key_averages()
    rows = []
    for item in averages:
        rows.append({'name': item.key, 'count': item.count,
                     'cpu_total_us': item.cpu_time_total, 'cpu_self_us': item.self_cpu_time_total,
                     'device_total_us': item.device_time_total, 'device_self_us': item.self_device_time_total})
    (out / 'operators.json').write_text(json.dumps(rows, indent=2) + '\n')
    (out / 'operators.txt').write_text(averages.table(sort_by='self_device_time_total', row_limit=120) + '\n')
    (out / 'profile-metadata.json').write_text(json.dumps({
        'profile_step': args.profile_step, 'profile_common_loss': args.profile_common_loss,
        'profile_fused_backbone': args.fused_backbone or args.profile_fused_backbone or (
            args.fp8 and args.fp8_backend in ('deepgemm-block128-fused', 'deepgemm-block128-fast')),
        'fp8': args.fp8, 'fp8_backend': getattr(args, 'fp8_backend', 'torchao') if args.fp8 else None,
        'fp8_fused_loss': args.fp8_fused_loss,
        'fp8_skip_checkpoint_transpose': args.fp8_skip_checkpoint_transpose,
        'uncheckpointed_tail_layers': args.uncheckpointed_tail_layers,
        'train_source_sha256': hashlib.sha256((ROOT / 'train.py').read_bytes()).hexdigest(),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        'note': 'Device times are kernel durations and may overlap; profile step is excluded from steady-state timing.'
    }, indent=2) + '\n')
    print(f'profile_saved={out}', flush=True)


def instrument(source):
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise RuntimeError('Training source changed; profile instrumentation needs review: ' + repr(old[:100]))
        source = source.replace(old, new, 1)

    replace("    p.add_argument('--fp8-loss-chunk-size', type=int, default=8192)\n",
            "    p.add_argument('--fp8-loss-chunk-size', type=int, default=8192)\n"
            "    p.add_argument('--profile-output', required=True)\n"
            "    p.add_argument('--profile-step', type=int, default=8)\n"
            "    p.add_argument('--profile-common-loss', action='store_true')\n"
            "    p.add_argument('--profile-fused-backbone', action='store_true')\n")
    replace("    return model.fused_loss(model.lm_head.weight, hidden.reshape(-1, hidden.size(-1)), labels.reshape(-1))\n",
            "    with torch.profiler.record_function('profile.output_head.liger'):\n"
            "        return model.fused_loss(model.lm_head.weight, hidden.reshape(-1, hidden.size(-1)), labels.reshape(-1))\n")
    replace("    model = model.to(device)\n", "    model = _prepare_profile_model(model, args)\n    model = model.to(device)\n")
    replace("        while True:\n            step_start = time.monotonic()\n",
            "        while True:\n"
            "            if step + 1 == args.profile_step:\n"
            "                profiler, profile_cleanup = _start_profile(train_model, args)\n"
            "            step_start = time.monotonic()\n")
    replace("            x, y = next(data)\n            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)\n",
            "            with torch.profiler.record_function('profile.data_loading_and_transfer'):\n"
            "                x, y = next(data)\n"
            "                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)\n")
    replace("            with torch.autocast('cuda', dtype=torch.bfloat16):\n"
            "                loss = train_model(input_ids=x, labels=y)\n"
            "                loss = loss * (local_valid * world / global_valid)\n"
            "            loss.backward()\n",
            "            with torch.profiler.record_function('profile.forward_and_loss'):\n"
            "                with torch.autocast('cuda', dtype=torch.bfloat16):\n"
            "                    loss = train_model(input_ids=x, labels=y)\n"
            "                    loss = loss * (local_valid * world / global_valid)\n"
            "            with torch.profiler.record_function('profile.backward'):\n"
            "                loss.backward()\n")
    replace("            for opt in optimizers:\n                opt.step()\n",
            "            for opt in optimizers:\n"
            "                with torch.profiler.record_function('profile.optimizer.' + type(opt).__name__):\n"
            "                    opt.step()\n")
    replace("            if streak >= args.stop_streak or (args.max_steps is not None and step >= args.max_steps):\n",
            "            if step == args.profile_step:\n"
            "                _finish_profile(profiler, profile_cleanup, args)\n"
            "            if streak >= args.stop_streak or (args.max_steps is not None and step >= args.max_steps):\n")
    return source


if __name__ == '__main__':
    source = instrument((ROOT / 'train.py').read_text())
    if sys.argv[1:] == ['--check']:
        compile(source, str(ROOT / 'train.py'), 'exec')
        print('profile instrumentation source=pass')
    else:
        if '--fp8' in sys.argv and not any(arg.startswith('deepgemm-block128') for arg in sys.argv):
            import subprocess
            output = Path(sys.argv[sys.argv.index('--profile-output') + 1])
            subprocess.run([sys.executable, str(ROOT / 'playground/dingruiyi/environment/test-fp8-profiler.py'),
                            str(output / 'smoke')], check=True)
        namespace = {'__name__': '__main__', '__file__': str(ROOT / 'train.py'),
                     '_prepare_profile_model': prepare_profile_model,
                     '_start_profile': start_profile, '_finish_profile': finish_profile}
        exec(compile(source, str(ROOT / 'train.py'), 'exec'), namespace)
