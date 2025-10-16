### CESUMA - Jovany Zapata Hernandez
### MIA102
### Actividad 5 Punto 1
### Actividad: Red Neuronal artificial para predecir ventas.
import numpy as np; import pandas as pd; import tensorflow as tf; from keras.models import Sequential
from keras.layers import Dense; from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split; from sklearn.metrics import mean_squared_error
### Creamos la simulacion de los datos para 500 registros
np.random.seed(42); n = 500 ### Sembramos las semilla fijas para la reproducibilidad.
tf.random.set_seed(42)
precio = np.random.uniform(10, 100, n)         ### El rango de precios estara dado entre 10 y 100
reseñas = np.random.randint(1, 500, n)         ### El numero de reseñas de 1 a 500.
tipo = np.random.choice(["A", "B", "C"], n)    ### Categorias asignadas  a los productos
# Para nuestro caso vamoa a suponer que las ventas dependen inversamente del precio y positivamente de las reseñas y del tipo de producto
ventas = 2000 - (15 * precio) + (3 * reseñas) + \
         np.where(tipo == "A", 300, np.where(tipo == "B", 150, 0)) + \
         np.random.normal(0, 100, n)
### Preparamos los datos
df = pd.DataFrame({"precio": precio, "reseñas": reseñas, "tipo": tipo, "ventas": ventas})
encoder = OneHotEncoder(sparse_output=False) ### Codificamos la variable categorica "tipo"
tipo_encoded = encoder.fit_transform(df[["tipo"]])
### Realizamos combinacion de las variables de entrada
X = np.column_stack((df["precio"], df["reseñas"], tipo_encoded))
y = df["ventas"].values
scaler = StandardScaler()  ### Escalamos la variables ente una media 0 y la desviacion estadar 1.
X_scaled = scaler.fit_transform(X)
### Aqui dividimos los datos unos para entrenamiento y otros para pruebas.
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
modelo = Sequential([ ### Contruimos el modelo MLP
    #Dense(16, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(8, activation='relu'),
    Dense(1)  # salida continua (regresion)
])
### Compilamos y entrenamos
modelo.compile(optimizer='adam', loss='mse')
hist = modelo.fit(X_train, y_train, epochs=50, validation_split=0.2, verbose=0)
### Evaluamos el modelo
y_pred = modelo.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Error cuadrático medio (MSE): {mse:.2f}")
import matplotlib.pyplot as plt ### Mostramos el aprendizaje
plt.plot(hist.history['loss'], label='Entrenamiento')
plt.plot(hist.history['val_loss'], label='Validacion')
plt.title("Evolucion del error durante el entrenamiento")
plt.xlabel("Epocas")
plt.ylabel("Error (MSE)")
plt.legend()
plt.show()