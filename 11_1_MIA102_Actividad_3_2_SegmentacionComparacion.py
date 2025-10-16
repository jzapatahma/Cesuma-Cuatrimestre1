### CESUMA - Jovany Zapata Hernandez
### MIA102
### Actividad 3 Punto 2
### Actividad: Compara k-means con k-median
import pandas as pd; import numpy as np; from sklearn.cluster import KMeans; import matplotlib.pyplot as plt
np.random.seed(42); n = 500 ### Simulamos los datos
data = pd.DataFrame({ 'frecuencia_compra': np.random.randint(1, 20, n), 'ticket_promedio': np.random.uniform(10, 500, n),
    'categorias_preferidas': np.random.randint(1, 6, n), 'reseñas_escritas': np.random.randint(0, 50, n)})
k = 3 ### Modelo K-Means
kmeans = KMeans(n_clusters=k, random_state=42)
data['cluster_kmeans'] = kmeans.fit_predict(data)
def kmedians(X, k, max_iter=100): ### Modelo K-Medians implementacion manual
    np.random.seed(42)
    medians = X[np.random.choice(len(X), k, replace=False)]
    for _ in range(max_iter): # Distancia Manhattan        
        dist = np.abs(X[:, np.newaxis] - medians).sum(axis=2); labels = np.argmin(dist, axis=1); new_medians = np.copy(medians)
        for i in range(k):
            if np.any(labels == i):
                new_medians[i] = np.median(X[labels == i], axis=0)
        if np.allclose(medians, new_medians):
            break
        medians = new_medians
    return labels, medians
X = data[['frecuencia_compra', 'ticket_promedio', 'categorias_preferidas', 'reseñas_escritas']].values
labels, medians = kmedians(X, k=3); data['cluster_kmedians'] = labels; centros_kmedians = pd.DataFrame(medians, columns=data.columns[:-2])
### Clasificacion cualitativa
def clasificar_ticket(valor):
    if valor > 300:
        return 'Alta'
    elif valor > 150:
        return 'Media'
    else:
        return 'Baja'
centros_kmeans = pd.DataFrame(kmeans.cluster_centers_, columns=data.columns[:-2])
centros_kmeans['perfil_ticket'] = centros_kmeans['ticket_promedio'].apply(clasificar_ticket)
centros_kmedians['perfil_ticket'] = centros_kmedians['ticket_promedio'].apply(clasificar_ticket)
print("\nCentros K-Means:"); print(centros_kmeans); print("\nCentros K-Medians (manual):"); print(centros_kmedians)
plt.figure(figsize=(10,5)) ### Visualizacion
plt.subplot(1,2,1)
plt.scatter(data['frecuencia_compra'], data['ticket_promedio'], c=data['cluster_kmeans'], cmap='viridis', s=40)
plt.scatter(centros_kmeans['frecuencia_compra'], centros_kmeans['ticket_promedio'], color='red', marker='X', s=200)
plt.title('K-Means')
plt.subplot(1,2,2)
plt.scatter(data['frecuencia_compra'], data['ticket_promedio'], c=data['cluster_kmedians'], cmap='plasma', s=40)
plt.scatter(centros_kmedians['frecuencia_compra'], centros_kmedians['ticket_promedio'], color='red', marker='X', s=200)
plt.title('K-Medians (manual)')
plt.suptitle("Comparación: K-Means vs K-Medians")
plt.show()