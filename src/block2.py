import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as m

print("========== ПР 15-16 | Блок 2 (Варіант 1): A/B тест Redis та парна регресія ==========")
# Частина 1: Двовибірковий t-тест
n1, x1, s1 = 50, 45.2, 8.1
n2, x2, s2 = 50, 38.6, 7.4
alpha = 0.05

t_stat, p_val = stats.ttest_ind_from_stats(x1, s1, n1, x2, s2, n2)
sp = np.sqrt(((n1 - 1)*s1**2 + (n2 - 1)*s2**2) / (n1 + n2 - 2))
cohens_d = (x1 - x2) / sp

print(f"t-статистика = {t_stat:.4f}, p-value = {p_val:.6f}")
print(f"Розмір ефекту Cohen's d = {cohens_d:.4f}")
if p_val < alpha:
    print("Висновок A/B: відхиляємо H0, новий кеш B статистично значуще швидший за A.\n")
else:
    print("Висновок A/B: різниця статистично не значуща.\n")

# Частина 2: Парна лінійна регресія (Час відгуку Y від CPU X)
np.random.seed(42)
cpu_load = np.random.uniform(20, 90, 50)
latency = 12.0 + 0.42 * cpu_load + np.random.normal(0, 3.0, 50)

slope, intercept, r_val, p_reg, _ = stats.linregress(cpu_load, latency)
r2 = r_val**2

print(f"Рівняння регресії: y_hat = {intercept:.2f} + {slope:.4f} * X")
print(f"Кореляція Пірсона r = {r_val:.4f}, коефіцієнт детермінації R^2 = {r2:.4f}")

m.figure(figsize=(8, 4))
m.scatter(cpu_load, latency, color='blue', alpha=0.7, label='Виміри системи')
m.plot(cpu_load, intercept + slope * cpu_load, color='red', lw=2, label=f'Регресія (R^2={r2:.2f})')
m.title('ПР 15-16 | Блок 2: Залежність часу відгуку від завантаження CPU')
m.xlabel('Завантаження CPU (%)')
m.ylabel('Час відгуку (мс)')
m.grid(True, linestyle='--')
m.legend()
m.show()