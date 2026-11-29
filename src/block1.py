import numpy as np
import scipy.stats as stats

print("========== ПР 15-16 | Блок 1: Критерій згоди Пірсона chi^2 ==========")
bins = [60, 75, 90, 105, 120, 135, 150, 165, 180]
O = np.array([8, 22, 44, 52, 40, 20, 10, 4])
n = 200
x_bar = 112.5
S = 21.4
alpha = 0.05

# 1. Теоретичні ймовірності та очікувані частоти
p_i = np.array([
    stats.norm.cdf((bins[i+1] - x_bar) / S) - stats.norm.cdf((bins[i] - x_bar) / S)
    for i in range(len(O))
])
E = n * p_i

# 2-4. Статистика chi^2, ступені свободи та критичне значення
chi2_obs = np.sum((O - E)**2 / E)
df = len(O) - 1 - 2  # k - 1 - m (m=2 оцінені параметри: mu та sigma)
chi2_crit = stats.chi2.ppf(1 - alpha, df=df)
p_value = 1 - stats.chi2.cdf(chi2_obs, df=df)

print(f"chi^2 спостережуване = {chi2_obs:.4f}")
print(f"chi^2 критичне (df={df}, alpha={alpha}) = {chi2_crit:.4f}")
print(f"p-value = {p_value:.4f}")

# 5. Статистичний висновок
if p_value < alpha:
    print("Висновок: відхиляємо H0 (розподіл не є нормальним).")
else:
    print("Висновок: приймаємо H0 (дані узгоджуються з нормальним законом розподілу).")
