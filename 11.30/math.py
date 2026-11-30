import numpy as np
from scipy import stats

x = np.array([10.2, 10.4, 9.8, 10.6, 10.5, 10.1, 10.3, 10.7, 10.2, 10.4])
res = stats.ttest_1samp(x,popmean=10)

print(res.statistic)
print(res.pvalue)
print(res.confidence_interval(0.95))

rng = np.random.default_rng(42)
for n in [10,30,100]:
    samples = rng.normal(loc=10,scale=2,size=(10000,n))
    res = stats.ttest_1samp(samples, popmean=10, axis=1)
    reject_rate = np.mean(res.pvalue < 0.05)
    print(f"A组 n={n}: 拒绝率 = {reject_rate:.4f}")

for n in [10,30,100]:
    samples = rng.normal(loc=10.5,scale=2,size=(10000,n))
    res = stats.ttest_1samp(samples, popmean=10, axis=1)
    reject_rate = np.mean(res.pvalue < 0.05)
    print(f"B组 n={n}: 拒绝率 = {reject_rate:.4f}")
