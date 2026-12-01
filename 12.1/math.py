import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

mu_0 = 10
true_means = [10.25, 10.5, 11.0]
sigma = 2
sample_sizes = [10, 30, 50, 100, 150, 200, 300]
n_sim = 5000
alpha = 0.05
rng = np.random.default_rng(42)


for mu in true_means:                     # 修正1：true_means 是列表，不能加括号调用
    powers = []
    for n in sample_sizes:
        samples = rng.normal(loc=mu, scale=sigma, size=(n_sim, n))
        res = stats.ttest_1samp(samples, popmean=mu_0, axis=1)
        power = np.mean(res.pvalue < alpha)
        powers.append(power)

    d = (mu - mu_0) / sigma
    plt.plot(sample_sizes, powers, marker='o', label=f'True mean = {mu} (d={d:.3f})')

# 修正2：以下绘图设置移出循环，只执行一次（原来每次循环都重画一遍）
plt.axhline(y=0.80, color='red', linestyle='--', label='Target Power = 0.80')
plt.xlabel('Sample Size (n)')
plt.ylabel('Statistical Power (Reject Rate)')
plt.title('Statistical Power Curves (alpha = 0.05)')
plt.legend()
plt.grid(True, alpha=0.3)

# 修正3：保存到脚本所在目录，替代会阻塞的 plt.show()
plt.tight_layout()
plt.savefig('power_curves.png', dpi=150)
print('saved: power_curves.png')