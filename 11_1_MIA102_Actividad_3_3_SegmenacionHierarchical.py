### CESUMA - Jovany Zapata Hernandez
### MIA102
### Actividad 3 Punto 3
### Actividad: Compara k-means con k-median
import pandas as pd; import numpy as np; from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import matplotlib.pyplot as plt; from sklearn.preprocessing import StandardScaler
np.random.seed(42); n = 30  # numero de productos simulados
productos = pd.DataFrame({
    'producto': [f'Producto_{i+1}' for i in range(n)],
    'precio': np.random.uniform(5, 500, n),            # precio del producto
    'categoria': np.random.randint(1, 6, n),           # numero de categoria
    'frecuencia_venta': np.random.randint(10, 1000, n) # cantidad de ventas mensuales
})
### Normalizacion de variables
### Debemos escalar los datos para que todas las variables tengan la misma influencia
scaler = StandardScaler()
X_scaled = scaler.fit_transform(productos[['precio', 'categoria', 'frecuencia_venta']])
### Clustering jerarquico
### 'ward' minimiza la varianza dentro de los grupos (similar a K-Means)
Z = linkage(X_scaled, method='ward')
### Dendrograma 
plt.figure(figsize=(10, 6))
dendrogram(Z, labels=productos['producto'].values, leaf_rotation=90)
plt.title("Dendrograma - Clustering Jerárquico de Productos")
plt.xlabel("Productos")
plt.ylabel("Distancia (nivel de similitud)")
plt.tight_layout()
plt.show()
k = 3
productos['cluster'] = fcluster(Z, k, criterion='maxclust')
### Resultados
print("\nAgrupamiento de productos (Clustering Jerárquico):")
print(productos[['producto', 'precio', 'categoria', 'frecuencia_venta', 'cluster']])

### Determinar numero óptimo de grupos
### Observa el dendrograma: el punto donde se puede "cortar" antes de un gran salto vertical
### Supongamos que visualmente elegimos 3 grupos