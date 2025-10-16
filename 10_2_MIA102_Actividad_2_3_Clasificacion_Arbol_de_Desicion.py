### CESUMA - Jovany Zapata Hernandez
### MIA102
### Actividad 2 Punto 3
### Modelo de clasificacion arbol de desicion.
from sklearn.tree import DecisionTreeClassifier, plot_tree; from sklearn.model_selection import train_test_split
import pandas as pd; import numpy as np; import matplotlib.pyplot as plt
## Simularemos datos como en el mundo real.
np.random.seed(42)  # Esta funcion es necesaria para fijar el punto de partida de los numeros aleatorios 
n = 100             # Registros totales en la data.
datos = {'precio': np.random.randint(80, 500, n),'reseñas': np.random.randint(1, 100, n),'popularidad': np.random.randint(50, 100, n)}
### Si tenemos en cuenta la rotación dependera de las reseñas y popularidad (a popularidad mas alta, mas alta sera su rotacion)
rotacion_prob = 0.01 * datos['reseñas'] + 0.02 * datos['popularidad'] - 0.001 * datos['precio'] # Esta linea crea una “probabilidad teorica” de que un producto tenga alta rotacion.
umbral = np.median(rotacion_prob)  # Los productos por encima del umbral se considerarán “Alta rotacion”, y al contrario seria “Baja rotacin”.
datos['rotacion'] = (rotacion_prob > umbral).astype(int) # Aqui se crea una etiqueta binaria ( 0 o 1), 1= a alta rotacion.
df = pd.DataFrame(datos)
X = df[['precio', 'reseñas', 'popularidad']]    # Variables predictoras
y = df['rotacion']                              # Variable objetivo.
### Dividimos la data un porcentaje para el entrenamiento y otro para las pruebas.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
# Entrenamos un arbol de decision
arbol = DecisionTreeClassifier(max_depth=3, random_state=42)
arbol.fit(X_train, y_train)
# Evaluamos el modelo
accuracy = arbol.score(X_test, y_test)
print(f"\n Precisión del modelo: {accuracy:.2f}")
# Visualizamos el árbol
plt.figure(figsize=(10,6))
plot_tree(arbol, feature_names=['precio', 'reseñas', 'popularidad'],
          class_names=['Baja rotación', 'Alta rotación'],
          filled=True, rounded=True)
plt.show()
# Creamos el nuevo producto
nuevo_producto = pd.DataFrame({'precio':[200], 'reseñas':[60], 'popularidad':[85]})
prediccion = arbol.predict(nuevo_producto)
probabilidad = arbol.predict_proba(nuevo_producto)
print("\n Nuevo producto:")
print(nuevo_producto)
print(f"\nPredicción: {'Alta rotación' if prediccion[0]==1 else 'Baja rotación'}")
print(f"Probabilidad Alta rotación:  {probabilidad[0][1]:.2f} \n")


# ================================
# 4️⃣ IMPORTANCIA DE LAS VARIABLES
# ================================
importancias = pd.DataFrame({
    'Variable': X.columns,
    'Importancia': arbol.feature_importances_
}).sort_values(by='Importancia', ascending=False)

print("\n🔍 Importancia de cada característica:\n")
print(importancias)