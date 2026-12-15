import csv
from pathlib import Path
import numpy as np

def run_monte_carlo_experimet(n_samples:int = 100_000,seed:int = 42,output_csv:str = "monte_carlo_results.csv") -> list[dict]:
    mu_x,mu_y = 10.0, 5.0
    sigma_x,sigma_y = 2.0, 3.0
    var_x,var_y = sigma_x ** 2,sigma_y ** 2


    rhos = [-0.8,0.0,0.8]
    combos = [
        ("Z1 = X + Y", 1.0, 1.0, 0.0),
        ("Z2 = X - Y", 1.0, -1.0, 0.0),
        ("Z3 = 2X - 3Y + 5", 2.0, -3.0, 5.0),
    ]

    rng = np.random.default_rng(seed)
    records = []

    for rho in rhos:
        cov_xy = rho * sigma_x * sigma_y
        cov_matrix = np.array([
            [var_x, cov_xy],
            [cov_xy, var_y],
        ], dtype=float)
        samples = rng.multivariate_normal(mean=[mu_x, mu_y], cov=cov_matrix, size=n_samples)
        X = samples[:, 0]
        Y = samples[:, 1]

        for expr,a,b,c in combos:
            theo_mean = a * mu_x + b * mu_y + c
            theo_var = (a ** 2) * var_x + (b ** 2) * var_y + 2 * a * b * cov_xy
            Z = a * X + b * Y + c
            emp_mean = float(np.mean(Z))
            emp_var = float(np.var(Z, ddof=1))
            mean_abs_err = abs(emp_mean - theo_mean)
            var_rel_err = abs(emp_var - theo_var) / theo_var
            assert mean_abs_err <= 0.2, f"Mean error {mean_abs_err:.4f} > 0.2 for {expr} (rho={rho})"
            assert var_rel_err <= 0.03, f"Var rel error {var_rel_err:.4%} > 3% for {expr} (rho={rho})"
            records.append({
                "rho": rho,
                "expression": expr,
                "theoretical_mean": round(theo_mean, 4),
                "empirical_mean": round(emp_mean, 4),
                "theoretical_variance": round(theo_var, 4),
                "empirical_variance": round(emp_var, 4),
            })

    fieldnames = [
        "rho",
        "expression",
        "theoretical_mean",
        "empirical_mean",
        "theoretical_variance",
        "empirical_variance",
    ]

    with open(output_csv, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()      # 写入第一行表头（即 fieldnames 的 6 个列名）
        writer.writerows(records) # 一次性将 9 条字典记录全部写入 CSV

    return records


if __name__ == "__main__":
    results = run_monte_carlo_experimet()
    print(f"成功完成 {len(results)} 组蒙特卡洛实验，已保存至 monte_carlo_results.csv：\n")
    for row in results:
        print(row)