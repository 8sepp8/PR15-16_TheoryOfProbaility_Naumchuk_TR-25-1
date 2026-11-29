import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as m

print("========== ПР 15-16 | Блок 3: Множинна регресія та ANOVA ==========")
np.random.seed(42)
n = 100

# 1. Генерація даних: Y = 10 + 0.5*X1 + 1.2*X2 + eps
X1 = np.random.uniform(20, 90, n)
X2 = np.random.uniform(5, 50, n)
eps = np.random.normal(0, 4, n)
Y = 10 + 0.5 * X1 + 1.2 * X2 + eps

# 2-4. Побудова OLS моделі та ANOVA
X_design = sm.add_constant(np.column_stack((X1, X2)))
model = sm.OLS(Y, X_design).fit()

b0, b1, b2 = model.params
print(f"Оцінені коефіцієнти: beta0 = {b0:.3f}, beta1 = {b1:.3f}, beta2 = {b2:.3f}")
print(f"R^2 = {model.rsquared:.4f}, R^2_adj = {model.rsquared_adj:.4f}")
print(f"ANOVA F-статистика = {model.fvalue:.2f}, F p-value = {model.f_pvalue:.4e}")

# 5. Графіки Y vs Y_hat та залишків
Y_hat = model.fittedvalues
residuals = model.resid

fig, (ax1, ax2) = m.subplots(1, 2, figsize=(12, 4))
ax1.scatter(Y, Y_hat, color='teal', alpha=0.7)
ax1.plot([Y.min(), Y.max()], [Y.min(), Y.max()], color='red', linestyle='--')
ax1.set_title('Фактичні Y проти прогнозованих Y_hat')
ax1.set_xlabel('Y (факт)')
ax1.set_ylabel('Y_hat (прогноз)')
ax1.grid(True, linestyle='--')

ax2.scatter(Y_hat, residuals, color='darkorange', alpha=0.7)
ax2.axhline(0, color='black', linestyle='--')
ax2.set_title('Графік залишків (Residuals)')
ax2.set_xlabel('Y_hat (прогноз)')
ax2.set_ylabel('Залишки e_i')
ax2.grid(True, linestyle='--')

m.tight_layout()
m.show()
