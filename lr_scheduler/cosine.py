import math


def cosine_lr_factor(step, cycle_steps, min_lr_ratio=0.1, *, full_cycle=False):
    offset = step % cycle_steps
    angle = math.tau * offset / cycle_steps if full_cycle else math.pi * (offset / (cycle_steps - 1))
    return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(angle))
