from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def run_monte_carlo_variance_Experiment(seed: int = 42,n_samples: int = 100_000,probs: tuple[float, ...] = (0.1, 0.2, 0.5, 0.8, 0.9),mu0: float = 10.0,sigma0: float = 2.0,mu1: float = 30.0,sigma1: float = 4.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []

    for p in probs:
        theo_mean = (1.0 - p) * mu0 + p * mu1
        theo_within = (1.0 - p) * (sigma0 ** 2) + p * (sigma1 ** 2)
        theo_between = p * (1.0 - p) * ((mu1 - mu0) ** 2)
        theo_var = theo_within + theo_between

        y = (rng.random(n_samples) < p).astype(int)
        x = np.empty(n_samples, dtype=float)

        mask0 = y == 0
        mask1 = y == 1
        n0 = int(np.sum(mask0))
        n1 = int(np.sum(mask1))

        x[mask0] = rng.normal(loc=mu0, scale=sigma0, size=n0)
        x[mask1] = rng.normal(loc=mu1, scale=sigma1, size=n1)

        # 3. 经验总体统计量与经验方差分解（统一采用 ddof=0 + 实际样本分组比例）
        emp_mean = float(np.mean(x))
        emp_var = float(np.var(x, ddof=0))

        w0 = n0 / n_samples
        w1 = n1 / n_samples
        m0 = float(np.mean(x[mask0]))
        m1 = float(np.mean(x[mask1]))
        v0 = float(np.var(x[mask0], ddof=0))
        v1 = float(np.var(x[mask1], ddof=0))

        within_var = w0 * v0 + w1 * v1
        between_var = w0 * ((m0 - emp_mean) ** 2) + w1 * ((m1 - emp_mean) ** 2)
        assert np.isclose(emp_var, within_var + between_var, atol=1e-10), (
            f"方差分解不一致: {emp_var} != {within_var + between_var}"
        )

        records.append({
            "high_load_probability": p,
            "theoretical_mean": theo_mean,
            "empirical_mean": emp_mean,
            "theoretical_variance": theo_var,
            "empirical_variance": emp_var,
            "within_variance": within_var,
            "between_variance": between_var,
            "theoretical_within": theo_within,
            "theoretical_between": theo_between,
        })

    return pd.DataFrame(records)

def plot_results(df: pd.DataFrame, output_path: Path, mu0=10.0, sigma0=2.0, mu1=30.0, sigma1=4.0) -> None:
    # 生成平滑理论曲线 (0% ~ 100%)
    p_grid = np.linspace(0.0, 1.0, 101)
    theo_within_curve = (1.0 - p_grid) * (sigma0 ** 2) + p_grid * (sigma1 ** 2)
    theo_between_curve = p_grid * (1.0 - p_grid) * ((mu1 - mu0) ** 2)
    theo_total_curve = theo_within_curve + theo_between_curve

    plt.figure(figsize=(10, 6))

    # 理论曲线（实线）
    plt.plot(p_grid * 100, theo_total_curve, color="#3b82f6", linewidth=2, label="Theoretical Total Variance")
    plt.plot(p_grid * 100, theo_between_curve, color="#f97316", linewidth=2, label="Theoretical Between Variance")
    plt.plot(p_grid * 100, theo_within_curve, color="#22c55e", linewidth=2, label="Theoretical Within Variance")

    # 模拟结果（散点）
    p_pct = df["high_load_probability"] * 100
    plt.scatter(p_pct, df["empirical_variance"], color="#1d4ed8", s=60, zorder=5, label="Empirical Total Variance")
    plt.scatter(p_pct, df["between_variance"], color="#c2410c", s=60, zorder=5, label="Empirical Between Variance")
    plt.scatter(p_pct, df["within_variance"], color="#15803d", s=60, zorder=5, label="Empirical Within Variance")

    plt.xlabel("High Load Probability (%)")
    plt.ylabel("Variance")
    plt.title("Total Variance Decomposition: Theoretical vs. Monte Carlo (n=100,000)")
    plt.xticks(np.arange(0, 101, 10), [f"{i}%" for i in range(0, 101, 10)])
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()


if __name__ == "__main__":
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    result_df = run_monte_carlo_variance_Experiment()

    # 按建议字段保存 CSV
    save_cols = [
        "high_load_probability",
        "theoretical_mean",
        "empirical_mean",
        "theoretical_variance",
        "empirical_variance",
        "within_variance",
        "between_variance",
    ]
    csv_path = out_dir / "variance_decomposition.csv"
    result_df[save_cols].to_csv(csv_path, index=False)

    print("=== 蒙特卡洛方差分解结果 ===")
    print(result_df[save_cols].round(4).to_string(index=False))
    print(f"\n结果已保存至: {csv_path}")

    fig_path = out_dir / "variance_decomposition.png"
    plot_results(result_df, fig_path)
    print(f"图表已保存至: {fig_path}")


