import numpy as np
import statsmodels.api as sm

print("========== ПР 15-16 | Блок 4 (Варіант 6): Регресія часу збірки CI/CD ==========")
np.random.seed(42)
n = 80

commits = np.random.randint(1, 20, n)
tests_count = np.random.randint(50, 600, n)
build_time = 1.2 + 0.15 * commits + 0.008 * tests_count + np.random.normal(0, 0.4, n)

X = sm.add_constant(np.column_stack((commits, tests_count)))
ols_model = sm.OLS(build_time, X).fit()

names = ['Константа (beta0)', 'Commits (beta1)', 'TestsCount (beta2)']
print(f"{'Фактор':<20} | {'Коефіцієнт':<12} | {'t-статистика':<14} | {'p-value':<12} | {'Значущий?'}")
print("-" * 78)
for name, coef, t_val, p_val in zip(names, ols_model.params, ols_model.tvalues, ols_model.pvalues):
    is_sig = "Так (p < 0.05)" if p_val < 0.05 else "Ні"
    print(f"{name:<20} | {coef:<12.4f} | {t_val:<14.2f} | {p_val:<12.4e} | {is_sig}")
