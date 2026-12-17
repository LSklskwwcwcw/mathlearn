import numpy as np

def run_simulation(n_tasks:int = 100_000,seed:int = 42) -> None:
    rng = np.random.default_rng(seed)
    is_high = rng.random(n_tasks) < 0.20
    is_normal = ~is_high

    fail_probs = np.where(is_high,0.15,0.02)
    is_fail = rng.random(n_tasks) < fail_probs
    is_ok = ~is_high


    runtimes = np.empty(n_tasks,dtype=float)
    n_normal = int(np.sum(is_normal))
    n_high = int(np.sum(is_high))

    runtimes[is_normal] = rng.choice([10, 20, 40], size=n_normal, p=[0.6, 0.3, 0.1])
    runtimes[is_high] = rng.choice([10, 20, 40], size=n_high, p=[0.1, 0.3, 0.6])

    results = [
        ("P(F ∩ N) 正常负载且故障", 0.016, np.mean(is_fail & is_normal)),
        ("P(F ∩ H) 高负载且故障",   0.030, np.mean(is_fail & is_high)),
        ("P(F)     总体故障概率",   0.046, np.mean(is_fail)),
        ("P(H | F) 故障时为高负载", 15 / 23, np.mean(is_high[is_fail])),
        ("P(H | F^c) 未故障高负载", 85 / 477, np.mean(is_high[is_ok])),
        ("E[T | N] 正常负载期望(s)", 16.0, np.mean(runtimes[is_normal])),
        ("E[T | H] 高负载期望(s)",   31.0, np.mean(runtimes[is_high])),
        ("E[T]     总体期望耗时(s)", 19.0, np.mean(runtimes)),
    ]

    print(f"{'指标':<24} | {'理论值':>10} | {'模拟值':>10} | {'绝对误差':>10}")
    print("-" * 64)
    for name, theo, emp in results:
        print(f"{name:<24} | {theo:>10.4f} | {emp:>10.4f} | {abs(emp - theo):>10.4f}")


if __name__ == "__main__":
    run_simulation()
