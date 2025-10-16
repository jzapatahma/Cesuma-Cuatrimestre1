### CESUMA - Jovany Zapata Hernandez
### MIA102
### Actividad 4 Punto 1
### Actividad: Comparacion de clasificadores lineales y no lineales tras la reduccion de dimensionalidad.
import numpy as np; import matplotlib.pyplot as plt
### Primero configuramos el entorno
np.random.seed(42); promociones = ["A", "B", "C"]
### Probabilidad real de obtener clic en cada promocion
prob_recompensa_real = [0.3, 0.5, 0.7]  # A=30%, B=50%, C=70%
### Asignamos parametros del algoritmo
epsilon = 0.1   # 10% del tiempo explora
n_episodios = 1000
### A continuacion las variables para aprendizaje
valores_estimados = np.zeros(len(promociones))  ### Valor promedio estimado por promocion
conteos = np.zeros(len(promociones))            ### Cuantas veces se ha mostrado cada una
recompensas = []                                ### Registro de recompensas obtenidas
### Los siguientes don los ciclo de aprendizaje
for i in range(n_episodios):
    ### Aqui decide si explora o explota
    if np.random.rand() < epsilon:
        accion = np.random.randint(len(promociones))  ### Si explora
    else:
        accion = np.argmax(valores_estimados)          ### Si explota    
    ### Crea la recompensa simulada donde (clic = 1 o no clic = 0)
    recompensa = np.random.rand() < prob_recompensa_real[accion]
    recompensas.append(recompensa)
    #### Actualiza conteos y valor promedio estimado
    conteos[accion] += 1
    valores_estimados[accion] += (recompensa - valores_estimados[accion]) / conteos[accion]
### Imprimimos los resultado
print("Frecuencia de seleccion por promocion:")
for i, p in enumerate(promociones):
    print(f"Promocion {p}: {conteos[i]} veces, Valor estimado = {valores_estimados[i]:.2f}")
print("\nPromocion aprendida como mos efectiva:", promociones[np.argmax(valores_estimados)])
### Visualizamos la los resultados
plt.bar(promociones, conteos, color='skyblue')
plt.title("Frecuencia con que el agente muestra cada promocion")
plt.xlabel("Promocion")
plt.ylabel("Veces seleccionada")
plt.show()
###
plt.plot(np.cumsum(recompensas) / np.arange(1, n_episodios + 1))
plt.title("Tasa promedio de clics aprendida con el tiempo")
plt.xlabel("Episodios")
plt.ylabel("Recompensa promedio acumulada")
plt.show()