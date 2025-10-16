### CESUMA - Jovany Zapata Hernandez
### MIA102
### Actividad 2 Punto 2
### Comparamos modelos de clasificacion.
import pandas as pd; import numpy as np; from sklearn.model_selection import train_test_split; from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB; from sklearn.neighbors import KNeighborsClassifier; from sklearn.svm import SVC; from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
## Simularemos datos como en el mundo real.
np.random.seed(42)  # Esta funcion es necesaria para fijar el punto de partida de los numeros aleatorios 
n = 200  # Registros totales en la data. 
datos = { 'precio': np.random.randint(80, 500, n),  # asignamos precios entre 80 y 500
    'categoria': np.random.randint(1, 4, n),  # tres categorías
    'reseñas': np.random.randint(1, 100, n),  # las reseñas estarian entre 1 y 10 de calificacion
    'popularidad': np.random.randint(50, 100, n)}  # asignamos un nivel de popularidad entre 50 y 100 
# Creamos una probabilidad de compra influenciada por las variables, para simular datos reales.
prob_compra = ( 0.001 * datos['precio'] + 0.01 * datos['reseñas'] + 0.02 * datos['popularidad'] + np.random.normal(0, 0.1, n))
# Convertimos esa probabilidad en 0 o 1 (compra o no compra) 
umbral = np.median(prob_compra); comprado = (prob_compra > umbral).astype(int); datos['comprado'] = comprado
df = pd.DataFrame(datos) ## Armamos la estructura de los datos
X = df[['precio', 'categoria', 'reseñas', 'popularidad']]   # Variables predictoras
y = df['comprado']                                          # Variable objetivo.
scaler = StandardScaler()                                   # Escalamos la variables ente una media 0 y la desviacion estadar 1.
X_scaled = scaler.fit_transform(X)
### Dividimos la data un porcentaje para el entrenamiento y otro para las pruebas.
X_train, X_test, y_train, y_test = train_test_split( X_scaled, y, test_size=0.3, random_state=42)
### Listamos los modelos
modelos = {"Regresión Logística": LogisticRegression(), "Naive Bayes": GaussianNB(), "KNN (k=5)": KNeighborsClassifier(n_neighbors=5), "SVM": SVC(probability=True)}
### Recorremos cada modelo, lo entrenamos y evaluamos
resultados = []
for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train); y_pred = modelo.predict(X_test); acc = accuracy_score(y_test, y_pred); prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred); f1 = f1_score(y_test, y_pred)
    resultados.append({"Modelo": nombre,"Accuracy": round(acc, 2),"Precision": round(prec, 2),"Recall": round(rec, 2),"F1-score": round(f1, 2)})
### Visualizamos los resultados para cada modelo
tabla_resultados = pd.DataFrame(resultados)
print("\n Comparación de modelos de clasificación (200 registros):\n")
print(tabla_resultados)
### realizamos la prediccion sobre un nuevo producto para cada modelo
# Creamos el nuevo producto
nuevo_producto = pd.DataFrame({ 
    'precio': [210],
    'categoria': [2],
    'reseñas': [18],
    'popularidad': [88]
    })

nuevo_producto_scaled = scaler.transform(nuevo_producto) # Lo escalamos entre una media 0 y la desviacion estadar 1.
print("\nProbabilidad de compra según cada modelo:\n")
for nombre, modelo in modelos.items():
    prob = modelo.predict_proba(nuevo_producto_scaled)[0][1]
    print(f"{nombre}: {prob:.2f}")