### CESUMA - Jovany Zapata Hernandez
### MIA102
### Actividad 2 Punto 1
### Predecir si un cliente comprara o no un producto, usando el metodo de la regresion logistica. 
import pandas as pd
# dividir el conjunto de datos en dos partes, una entrenamiento y otra para prueba.
from sklearn.model_selection import train_test_split
# Modelo de regresión logística, algoritmo de clasificación binaria, es decir, predice dos resultados posibles.
from sklearn.linear_model import LogisticRegression 
#  Esta clase se usa para normalizar las variables numéricas, entre una media 0 y desviación estándar 1.
from sklearn.preprocessing import StandardScaler 
datos = {  # Datos simulados para realizar el modelo de regresion logistica y predecir.
    'precio': [100, 200, 150, 300, 250, 180, 90, 400, 120, 220],
    'categoria': [1, 2, 1, 3, 2, 1, 1, 3, 2, 3], 
    'reseñas': [5, 20, 10, 30, 25, 15, 3, 50, 8, 40],
    'popularidad': [70, 90, 75, 95, 85, 80, 60, 98, 65, 93],
    'comprado': [0, 1, 0, 1, 1, 0, 0, 1, 0, 1]   # esta seria una etiqueta para los valores uno de dos posibles valores.
}
# Estructuramos los datos usando la estructura de datos (filas y columnas), mediante la libreria de Pandas.
df = pd.DataFrame(datos)  
X = df[['precio', 'categoria', 'reseñas', 'popularidad']]   # Variables predictoras.
y = df['comprado']                                          # Variable Objetivo.
scaler = StandardScaler()  # Escalamos la variables ente una media 0 y la desviacion estadar 1.
X_scaled = scaler.fit_transform(X)
# Dividimos la data un porcentaje para el entrenamiento y otro para las pruebas.
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)  
modelo = LogisticRegression()  # Ahora si, con lo anterior podemos entrenar el modelo.
modelo.fit(X_train, y_train)   
### Predicimos si adicionando un nuevo producto, sera comprado o no, segun el modulo entrenado y probado. 
nuevo_producto = pd.DataFrame({
    'precio': [210],
    'categoria': [2],
    'reseñas': [18],
    'popularidad': [88]
})
nuevo_producto_scaled = scaler.transform(nuevo_producto) # Escalar el nuevo producto para comparar manazanas con manzanas.
prob_compra = modelo.predict_proba(nuevo_producto_scaled)[0][1]  # Aqui calculamos la probabilidad de compra.
### Resultado de probabilidad.
print(f"\nProbabilidad de que el producto sea comprado: {prob_compra:.2f}")
if prob_compra > 0.5:
    print("El modelo de regresion logistica predice que este producto SERÁ comprado. \n")
else:
    print("El modelo de regresion logistica predice que este producto SERÁ comprado. \n")