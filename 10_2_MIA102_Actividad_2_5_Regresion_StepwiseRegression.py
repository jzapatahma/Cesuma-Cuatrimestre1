### CESUMA - Jovany Zapata Hernandez
### MIA102
### Actividad 2 Punto 5
### Modelo de regresion lineal con Stepwise Regression
import pandas as pd; import numpy as np; import statsmodels.api as sm
# 1️⃣ Simulación de datos
np.random.seed(42); n = 500
data = pd.DataFrame({'precio': np.random.uniform(10, 100, n),'reseñas_positivas': np.random.randint(0, 500, n),
    'promociones': np.random.randint(0, 2, n),'visibilidad': np.random.randint(1, 11, n)})
data['demanda'] = (-2 * data['precio'] + 0.8 * data['reseñas_positivas'] + 15 * data['promociones'] + np.random.normal(0, 10, n)) # Demanda simulada
def stepwise_selection(data, response, candidates): # 2️⃣ Función Stepwise Regression (Forward + Backward)
    selected = [];  remaining = candidates.copy(); current_score = float('-inf')        
    while remaining: # Metodo Forward selection
        scores_with_candidates = []
        for candidate in remaining:
            X = sm.add_constant(data[selected + [candidate]]); model = sm.OLS(response, X).fit(); scores_with_candidates.append((model.rsquared_adj, candidate))
        scores_with_candidates.sort(); best_new_score, best_candidate = scores_with_candidates[-1]
        if best_new_score > current_score:
            remaining.remove(best_candidate); selected.append(best_candidate); current_score = best_new_score
        else:
            break
    improved = True # Metodo Backward elimination
    while improved and len(selected) > 1:
        improved = False
        for candidate in selected.copy():
            X = sm.add_constant(data[[v for v in selected if v != candidate]])
            model = sm.OLS(response, X).fit()
            if model.rsquared_adj > current_score:
                selected.remove(candidate); current_score = model.rsquared_adj; improved = True
                break
    return selected
variables = ['precio', 'reseñas_positivas', 'promociones', 'visibilidad']; y = data['demanda'] # Aplicar Stepwise
selected_vars = stepwise_selection(data, y, variables)
print("Variables seleccionadas como predictores optimos:", selected_vars)
X_final = sm.add_constant(data[selected_vars]) # Ajustar modelo final con variables seleccionadas
modelo_final = sm.OLS(y, X_final).fit()
coeficientes = pd.DataFrame({ # Mostrar coeficientes del modelo final
    'Variable': modelo_final.params.index,
    'Coeficiente': modelo_final.params.values
})
print("\n Coeficientes del modelo final:")
print(coeficientes)
print(f"\n R² ajustado del modelo: {modelo_final.rsquared_adj:.3f}") # Mostrar R² ajustado



# Graficamos las variables seleccionadas
import matplotlib.pyplot as plt
import pandas as pd
# Crear DataFrame con los coeficientes (omitimos la constante para el gráfico)
coef_df = pd.DataFrame({
    'Variable': ['reseñas_positivas', 'precio', 'promociones'],
    'Coeficiente': [0.801, -2.039, 17.791]
})
# Graficar
plt.figure(figsize=(8,5))
bars = plt.bar(coef_df['Variable'], coef_df['Coeficiente'], color=['green','red','blue'])
plt.title("Impacto de cada variable predictora sobre la demanda")
plt.ylabel("Cambio promedio en la demanda")
plt.xlabel("Variables")
plt.grid(axis='y', linestyle='--', alpha=0.7)
# Mostrar el valor encima de cada barra
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height,
             f'{height:.2f}', ha='center', va='bottom')
plt.show()
