"""Step schedules for the e047 training recipe."""


def auxiliary_weights(progress, points):
    for (low, first, second), (high, next_first, next_second) in zip(points, points[1:]):
        if progress < high:
            phase = (progress - low) / (high - low)
            return first + (next_first - first) * phase, second + (next_second - second) * phase
    return tuple(points[-1][1:])


def lr_factor(step, cfg):
    factor = min(1., step / cfg['warmup'])
    anneal_after = cfg.get('anneal_after', cfg['steps'])
    if step > anneal_after:
        fraction = (step - anneal_after) / (cfg['steps'] - anneal_after)
        factor = 1 - (1 - cfg['final_lr_fraction']) * fraction
    if 'batch_lr_power' in cfg:
        factor *= (batch_repeats(step, cfg) / cfg['final_batch_repeats']) ** cfg['batch_lr_power']
    return factor


def ema_due(step, cfg):
    return step >= cfg.get('ema_start', cfg['steps'] + 1) and step % cfg['ema_every'] == 0


def validation_due(step, best, cfg):
    if step < cfg.get('first_validation_step', 1) and step < cfg['steps']:
        return False
    every = cfg.get('validation_every', cfg['steps'])
    for threshold, interval in cfg.get('validation_refinements', []):
        if best <= threshold:
            every = min(every, interval)
    return step == cfg['steps'] or step in cfg.get('extra_validation_steps', []) or step % every == 0


def batches_consumed(steps, cfg):
    """Count global base microbatches, including all completed curriculum stages."""
    base = cfg['accumulation']
    count, previous = 0, 0
    for end, repeats in cfg.get('batch_stages', []):
        assert end > previous and repeats >= 1
        count += max(0, min(end, steps) - previous) * repeats
        if steps <= end:
            return count * base
        previous = end
    return (count + (steps - previous) * cfg.get('final_batch_repeats', 1)) * base


def batch_repeats(step, cfg):
    for end, repeats in cfg.get('batch_stages', []):
        if step <= end:
            return repeats
    return cfg.get('final_batch_repeats', 1)
