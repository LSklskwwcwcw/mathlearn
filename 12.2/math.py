from scipy import stats
import numpy as np
import math

A = [10, 11, 9, 10, 12]
B = [8, 7, 9, 8, 10]
res = stats.ttest_ind(A, B,equal_var=False)
print("t-statistic:", res.statistic)
print("p-value:", res.pvalue)
print("degrees of freedom:", res.df)

rng = np.random.default_rng(42)
n_sim = 5000
alpha = 0.05
mu_a = 10
sigma_a = 1
n_a = 40
mu_b = 10
sigma_b = 3
n_b = 10

samples_a = rng.normal(loc=mu_a, scale=sigma_a, size=(n_sim, n_a))
samples_b = rng.normal(loc=mu_b, scale=sigma_b, size=(n_sim, n_b))

res_student = stats.ttest_ind(samples_a, samples_b, equal_var=True, axis=1)
reject_rate_student = np.mean(res_student.pvalue < alpha)

res_welch = stats.ttest_ind(samples_a, samples_b, equal_var=False, axis=1)
reject_rate_welch = np.mean(res_welch.pvalue < alpha)

print(f"Student t-test (equal_var=True) reject rate: {reject_rate_student:.4f}")
print(f"Welch t-test (equal_var=False) reject rate: {reject_rate_welch:.4f}")