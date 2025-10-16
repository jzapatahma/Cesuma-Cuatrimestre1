### CESUMA - Jovany Zapata Hernandez
### MIA102
### Actividad 3 Punto 1
### Actividad: Segmentación de clientes con K-Means
import pandas as pd; import numpy as np; from sklearn.cluster import KMeans; import matplotlib.pyplot as plt
### Simulacion datos de clientes
np.random.seed(42)
n = 500
data = pd.DataFrame({
    'frecuencia_compra': np.random.randint(1, 20, n),       # compras al mes
    'ticket_promedio': np.random.uniform(10, 500, n),       # valor promedio por compra
    'categorias_preferidas': np.random.randint(1, 6, n),    # cantidad de categorías favoritas
    'reseñas_escritas': np.random.randint(0, 50, n)         # número de reseñas escritas
})
### Aplicamos el modelo de K-Means
k = 3  # Numero de clústeres
kmeans = KMeans(n_clusters=k, random_state=42)
data['cluster'] = kmeans.fit_predict(data)
### Mostramos los centros de los clusteres
centros = pd.DataFrame(kmeans.cluster_centers_, columns=data.columns[:-1])
print("Centros de cada cluster:")
print(centros)
### Clasificación cualitativa (Alta, Media, Baja) basada en ticket promedio
def clasificar_ticket(valor):
    if valor > 300:
        return 'Alta'
    elif valor > 150:
        return 'Media'
    else:
        return 'Baja'
centros['perfil_ticket'] = centros['ticket_promedio'].apply(clasificar_ticket)
print("\nCentros con clasificación cualitativa del ticket promedio:")
print(centros[['frecuencia_compra', 'ticket_promedio', 'categorias_preferidas', 'reseñas_escritas', 'perfil_ticket']])
### Visualizacion sencilla (frecuencia_compra vs ticket_promedio)
plt.figure(figsize=(8,5))
plt.scatter(data['frecuencia_compra'], data['ticket_promedio'], c=data['cluster'], cmap='viridis', s=50)
plt.scatter(centros['frecuencia_compra'], centros['ticket_promedio'], color='red', marker='X', s=200, label='Centros')
plt.xlabel("Frecuencia de compra")
plt.ylabel("Ticket promedio")
plt.title("Segmentacion de clientes con K-Means")
plt.legend()
plt.show()







### Interpretación / uso en Amazon
print("""
Interpretación y uso práctico:
- Cada clúster representa un grupo de clientes con comportamientos similares.
- Amazon podría:
    * Enviar recomendaciones personalizadas según las categorías preferidas de cada grupo.
    * Ofrecer cupones de descuento a clientes con baja frecuencia de compra para incentivarlos.
    * Premiar a clientes con alta frecuencia o ticket promedio con ofertas exclusivas.
""")
