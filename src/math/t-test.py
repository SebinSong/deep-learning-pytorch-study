import matplotlib.pyplot as plt
import scipy.stats as stats
import numpy as np

n1 = 30
mean1 = 1
n2 = 40
mean2 = 2

data1 = mean1 + np.random.randn(n1)
data2 = mean2 + np.random.randn(n2)

def _():
  plt.plot(np.zeros(n1), data1, 'ro', markerfacecolor='w', markersize=14)
  plt.plot(np.ones(n2), data2, 'bs', markerfacecolor='w', markersize=14)
  plt.xlim([-1, 2])
  plt.xticks([0, 1], labels=['Group1', 'Group2'])
  plt.show()

# run a t-test on two sep datasets - a procedure to determine if the difference btw the means of the two dataset are
# statistically meaningful
t, p = stats.ttest_ind(data2, data1)

print(f'What\'s the p-value of the t-test result?: {p:>10.5f}')
print(f'And the t-value is {t:>10.5f}')

fig = plt.figure(figsize=(10, 4))
plt.rcParams.update({ 'font.size': 12 })
plt.plot(0 + np.random.randn(n1) / 15, data1, 'ro', markerfacecolor='w', markersize=12)
plt.plot(1 + np.random.randn(n2) / 15, data2, 'bs', markerfacecolor='w', markersize=12)
plt.xlim([-1, 2])
plt.xticks([0, 1], labels=['Group1', 'Group2'])
plt.title(f't={t:.3f}, p={p:.5f}')
plt.show()
