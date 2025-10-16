##  CESUMA - Jovany Zapata Henandez
##  MIA102
##  Actividad 1 Punto 3
##  Desarrolla un script básico con datos simulados.

import csv      ### Libreria para crear el archivo plano
import random   ### Libreria para que aleatoriamente nos de valores a azar.

### Aqui definimos las columnas del archivo plano.
columnas = ['ID_Pdto', 'Categoria_Pdto', 'Precio_Pdto', 'Cantidad_Pdto']

### Estructura Definir algunas categorías y precios base, esta clasificacion nos sirve para aplicar un modelo de IA.
### Las categorias contienen un valor minimo y maximos para sacar entre esos valores,
### aleatoriamente el precio del producto que se vendio en ese momento.
categorias = {
    'Aseo': (1000, 1500),
    'Ropa': (1501, 2000),
    'Hogar': (2001, 3000),
    'Escolar': (3001, 4000),
    'Lenceria': (4001, 5000),
    'Papeleria': (4001, 5000),
    'Muebles': (4001, 5000),
    'Electrodomestico': (4001, 5000),
    'Fertilizante': (4001, 5000),
    'Herramienta': (4001, 5000)
}

### Con las columnas y categorias ya podemos crear los registros para cada fila del archivo.
filas = []
for i in range(1, 999):  ### Este ciclo genera un registro de venta para un total de 999 productos ficticios vendidos.
    categoria = random.choice(list(categorias.keys()))  ### Elije aleatoriamente una categoria
    precio = random.randint(*categorias[categoria])     ### Entre su valor minimo y maximo selecciona el precio
    cantidad = random.randint(1, 50)                    ### Elije aleatoriamente una cantidad
    filas.append([f"P{i:003}", categoria, precio, cantidad])    ### Inserta los valores anterioes en una fila de la lista. 

### Con de las filas y columnas estructurados, podemos crear el archivo plano.
with open('Datos_Simulados_de_Ventas.csv', 'w', newline='', encoding='utf-8') as archivo:
    writer = csv.writer(archivo)    ### Abrimos el archivo
    writer.writerow(columnas)       ### Asignamos los titulos de las columnas a la cabecera.
    writer.writerows(filas)         ### Escribe los valores para cada fila anteriormente llenadas con los datos simulados.

print("Archivo CSV Creado Exitosamente.")   ### Mensaje final que corrobora que el archvo fue creado en la carpeta raiz.