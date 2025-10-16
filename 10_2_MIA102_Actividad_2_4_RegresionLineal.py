### CESUMA - Jovany Zapata Hernandez.
### MIA102.
### Actividad 2 Punto 4.
### Modelo de regresion lineal.
import pandas as pd; import numpy as np; from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
### Simularemos datos como en el mundo real.
np.random.seed(42)
n = 500  # Registros totales en la data.
### Creamos variables que afectan las ventas
datos = {'precio': np.random.randint(80, 500, n), 'reseñas': np.random.randint(1, 100, n),'popularidad': np.random.randint(50, 100, n),
    'descuento': np.random.uniform(0, 0.3, n)
}
### Simulamos las ventas reales según esas variables
ventas = ( 1000 - 2*datos['precio'] + 8*datos['reseñas'] + 10*datos['popularidad'] + 700*datos['descuento'] +  np.random.normal(0, 200, n)) 
df = pd.DataFrame(datos); df['ventas'] = ventas
X = df[['precio', 'reseñas', 'popularidad', 'descuento']]; y = df['ventas']
scaler = StandardScaler()           # Escalamos la variables ente una media 0 y la desviacion estadar 1.
X_scaled = scaler.fit_transform(X)  
### Listamos los modelos a entrenar
modelos = { "Regresion Lineal": LinearRegression(), "Ridge": Ridge(alpha=1.0), "Lasso": Lasso(alpha=0.1)}
resultados = []
for nombre, modelo in modelos.items():
    modelo.fit(X_scaled, y); r2 = modelo.score(X_scaled, y); resultados.append({"Modelo": nombre, "R²": round(r2, 3)})
resultados = pd.DataFrame(resultados)
print("\n Precision de cada modelo:\n")
print(resultados)
### Creamos el nuevo producto
nuevo_producto = pd.DataFrame({'precio': [250], 'reseñas': [45], 'popularidad': [80], 'descuento': [0.1]})
nuevo_scaled = scaler.transform(nuevo_producto)     # Escalamos la variables ente una media 0 y la desviacion estadar 1.
print("\n Prediccion de ventas para el nuevo producto:\n")
for nombre, modelo in modelos.items():
    pred = modelo.predict(nuevo_scaled)[0]
    print(f"{nombre}: {pred:.1f} unidades (estimadas para proxima semana/mes)")
# Mostramos la importancia segun las caracteristicas
coeficientes = pd.DataFrame({ "Variable": X.columns,"Lineal": modelos["Regresion Lineal"].coef_,
    "Ridge": modelos["Ridge"].coef_, "Lasso": modelos["Lasso"].coef_,
})
print("\n Comparacion de coeficientes por modelo:\n")
print(coeficientes.round(2))