import numpy as np
import scipy.stats as stats

A = [12, 18, 10, 25, 15, 20]
B = [11, 16, 9, 23, 14, 17]

res = stats.ttest_rel(A, B)
diff = np.array(A) - np.array(B)
res_1samp = stats.ttest_1samp(diff, popmean=0)

print("Paired t-test:")
print("t-statistic:", res.statistic)
print("p-value:", res.pvalue)
print("degrees of freedom:", res.df)

print("\nOne-sample t-test:")
print("t-statistic:", res_1samp.statistic)
print("p-value:", res_1samp.pvalue)


rng = np.random.default_rng(42)
mean = [10,9.5]
n_pairs = 30
n_sim = 3000
alpha = 0.05

for rho in [0, 0.5, 0.9]:
    cov = [[4, 4 * rho], [ 4 * rho, 4]]
    samples = rng.multivariate_normal(mean, cov, size=(n_sim, n_pairs))
    samples_a = samples[:, :, 0]
    samples_b = samples[:, :, 1]
    res = stats.ttest_rel(samples_a, samples_b, axis=1)
    power = np.mean(res.pvalue < alpha)
    print(f"\nPaired t-test with correlation {rho} {power:.4f}:")