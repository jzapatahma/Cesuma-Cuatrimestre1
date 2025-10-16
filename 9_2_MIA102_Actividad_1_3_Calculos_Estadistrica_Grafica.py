### CESUMA - Jovany Zapata Hernandez
### MIA102
### Actividad 1 Punto 3
### Analizar datos simulados.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
### Cargamos los datos del archivo csv
df = pd.read_csv('Datos_Simulados_de_Ventas.csv') # Pasamos la ruta donde se encuentra el archivo
# Mostrar las primeras filas
print("Primeras filas del archivo:") 
print(df.head(), "\n") # Mostramos solo las primeras filas del archivo, para verificar que si sea correcta la estructura.
precios = df['Precio_Pdto'].values      # cargamos el listado de precios del producto.
cantidades = df['Cantidad_Pdto'].values # Cargamos el listado de sus cantidades.
print("Estadisticas de precios:")       # Con la libreria de NumPy realizamos los calculos estadisticos.
print(f"Promedio: {np.mean(precios):,.2f}")
print(f"Desviacion estandar: {np.std(precios):,.2f}")
print(f"Precio maximo: {np.max(precios):,.2f}")
print(f"Precio minimo: {np.min(precios):,.2f}\n")
resumen = df.groupby('Categoria_Pdto').agg({    # Aprovechamos las categorias para analizar datos por grupos
    'Precio_Pdto': ['mean', 'max', 'min'],
    'Cantidad_Pdto': 'sum'
})
print("Detalle x categoria:")
print(resumen, "\n")        # Mostramos las graficas de descripcion de resultados
### Grafica 1
plt.figure(figsize=(10,5)) # Presentamos la Gráfico de barras, precio promedio por categoría y pasamos los parametros de su estructura.
df.groupby('Categoria_Pdto')['Precio_Pdto'].mean().plot(kind='bar', color='skyblue', edgecolor='black')
plt.title('Precio promedio x categoria'), plt.ylabel('Precio promedio'), plt.xlabel('Categoria de producto')
plt.grid(axis='y', linestyle='--', alpha=0.7), plt.tight_layout(), plt.show()
### Grafica 2
plt.figure(figsize=(8,5))  # Creamos el grafico de dispersion de precio vs cantidad
plt.scatter(df['Precio_Pdto'], df['Cantidad_Pdto'], color='orange', alpha=0.7), plt.title('Relacion Precio Vs Cantidad')
plt.xlabel('Precio del producto'), plt.ylabel('Cantidad disponible'), plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout(), plt.show()