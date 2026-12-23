from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def compute_loss_and_grads(
    x: np.ndarray,
    y: np.ndarray,
    w: float,
    b: float,
) -> tuple[float, float, float]:
    n = len(x)
    errors = w * x + b - y
    loss = float(np.mean(errors ** 2))
    grad_w = float((2.0 / n) * np.sum(errors * x))
    grad_b = float((2.0 / n) * np.sum(errors))
    return loss, grad_w, grad_b


def run_gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    lr: float,
    max_iters: int = 2000,
    w_init: float = 0.0,
    b_init: float = 0.0,
    diverge_threshold: float = 1e6,
) -> dict:
    w = float(w_init)
    b = float(b_init)
    loss_history: list[float] = []
    status = "completed"
    stop_reason = ""

    for step in range(1, max_iters + 1):
        loss, grad_w, grad_b = compute_loss_and_grads(x, y, w, b)

        # 检测 NaN / Inf 非有限损失
        if not np.isfinite(loss) or not np.isfinite(grad_w) or not np.isfinite(grad_b):
            status = "diverged"
            stop_reason = f"第 {step} 次迭代出现非有限值 (NaN/Inf)"
            break

        # 检测明显发散（损失超过阈值）
        if loss > diverge_threshold:
            loss_history.append(loss)
            status = "diverged"
            stop_reason = f"第 {step} 次迭代损失超过阈值 {diverge_threshold:.1e} (loss={loss:.2e})"
            break

        loss_history.append(loss)

        # 基于同一次迭代的旧参数同步更新 w 和 b
        w = w - lr * grad_w
        b = b - lr * grad_b

    return {
        "lr": lr,
        "w": w,
        "b": b,
        "final_loss": loss_history[-1] if loss_history else float("nan"),
        "steps": len(loss_history),
        "status": status,
        "stop_reason": stop_reason,
        "loss_history": loss_history,
    }

def main() -> None:
    x = np.array([1, 2, 3, 4, 5], dtype=float)
    y = np.array([2, 3, 5, 4, 6], dtype=float)

    # 1. 使用 np.linalg.lstsq 求最小二乘解析解作为对照
    design_matrix = np.column_stack([x, np.ones_like(x)])
    (w_ref, b_ref), _, _, _ = np.linalg.lstsq(design_matrix, y, rcond=None)
    ref_loss = float(np.mean((w_ref * x + b_ref - y) ** 2))
    print(f"=== 最小二乘对照解 (np.linalg.lstsq) ===")
    print(f"w_ref = {w_ref:.6f}, b_ref = {b_ref:.6f}, loss_ref = {ref_loss:.6f}\n")

    # 2. 四种学习率对比实验
    learning_rates = [0.001, 0.01, 0.05, 0.1]
    max_iters = 2000
    results = []

    print("=== 梯度下降实验结果 ===")
    for lr in learning_rates:
        res = run_gradient_descent(x, y, lr=lr, max_iters=max_iters)
        results.append(res)

        dw = abs(res["w"] - w_ref) if np.isfinite(res["w"]) else float("inf")
        db = abs(res["b"] - b_ref) if np.isfinite(res["b"]) else float("inf")

        if res["status"] == "diverged":
            print(f"lr={lr:<5} | [发散停止] 步数={res['steps']:<4} | 原因: {res['stop_reason']}")
        else:
            print(
                f"lr={lr:<5} | [完成] 步数={res['steps']:<4} | "
                f"w={res['w']:.6f} (|Δw|={dw:.6f}) | "
                f"b={res['b']:.6f} (|Δb|={db:.6f}) | "
                f"final_loss={res['final_loss']:.6f}"
            )

    # 3. 验收检查
    converged_ok = any(
        res["status"] == "completed"
        and abs(res["w"] - w_ref) <= 0.01
        and abs(res["b"] - b_ref) <= 0.01
        for res in results
    )
    has_diverged = any(res["status"] == "diverged" for res in results)
    print("\n=== 验收结果 ===")
    print(f"至少一种学习率误差 <= 0.01: {converged_ok}")
    print(f"识别出不收敛/发散学习率:    {has_diverged}")

    # 4. 绘制四种学习率的损失变化曲线（纵轴使用对数刻度，方便同时观察收敛与发散）
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "gd_loss_curves.png"

    plt.figure(figsize=(10, 6))
    for res in results:
        steps = np.arange(1, len(res["loss_history"]) + 1)
        label = f"lr = {res['lr']}" + (" (diverged)" if res["status"] == "diverged" else "")
        plt.plot(steps, res["loss_history"], linewidth=2, label=label)

    plt.axhline(ref_loss, color="gray", linestyle="--", linewidth=1.2, label=f"OLS min loss ({ref_loss:.2f})")
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("MSE Loss (log scale)")
    plt.title("Batch Gradient Descent Loss Curves Across Learning Rates")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.show()
    print(f"\n损失曲线已保存至: {fig_path}")


if __name__ == "__main__":
    main()