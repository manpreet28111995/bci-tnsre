from opacus.accountants.analysis import rdp as _rdp

ORDERS = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64)) + [128, 256, 512]


def epsilon(noise_multiplier, sample_rate, steps, delta):
    if noise_multiplier <= 0:
        return float("inf")
    r = _rdp.compute_rdp(q=sample_rate, noise_multiplier=noise_multiplier, steps=steps, orders=ORDERS)
    eps, _ = _rdp.get_privacy_spent(orders=ORDERS, rdp=r, delta=delta)
    return float(eps)


def noise_for_epsilon(target_eps, sample_rate, steps, delta, lo=0.3, hi=200.0, iters=60):
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if epsilon(mid, sample_rate, steps, delta) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi
