### CESUMA - Jovany Zapata Hernandez
### MIA102
### Actividad 3 Punto 4
### Actividad: Reduccion de dimensionalidad.
import pandas as pd; import numpy as np; from sklearn.decomposition import PCA; import matplotlib.pyplot as plt
# Simulacion de reseñas de productos
np.random.seed(42)
n = 200
reseñas = pd.DataFrame({
    'claridad': np.random.uniform(1, 5, n),
    'calidad': np.random.uniform(1, 5, n),
    'precio': np.random.uniform(1, 5, n),
    'entrega': np.random.uniform(1, 5, n),
    'satisfaccion': np.random.uniform(1, 5, n)
})
### Aplicamos PCA
pca = PCA(n_components=2)  ### Reducimos a 2 dimensiones principales
componentes = pca.fit_transform(reseñas)
### Creamos DataFrame con los componentes principales
pca_df = pd.DataFrame(componentes, columns=['Componente_1', 'Componente_2'])
print("Varianza explicada por cada componente:", pca.explained_variance_ratio_)
print("\n Datos transformados (primeras filas):")
print(pca_df.head())
# Visualizacion
plt.figure(figsize=(8,6))
plt.scatter(pca_df['Componente_1'], pca_df['Componente_2'], c='blue', alpha=0.6)
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.title('Reduccion de Dimensionalidad en Reseñas (PCA)')
plt.show()