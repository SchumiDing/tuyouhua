import math


def cosine_lr_factor(step, cycle_steps, min_lr_ratio=0.1):
    phase = (step % cycle_steps) / (cycle_steps - 1)
    return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * phase))
