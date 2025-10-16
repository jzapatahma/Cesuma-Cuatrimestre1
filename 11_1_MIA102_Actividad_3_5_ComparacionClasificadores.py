### CESUMA - Jovany Zapata Hernandez
### MIA102
### Actividad 3 Punto 5
### Actividad: Comparacion de clasificadores lineales y no lineales tras la reduccion de dimensionalidad.
import pandas as pd; import numpy as np; from sklearn.decomposition import PCA; from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression; from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report; import matplotlib.pyplot as plt
### Simulamos datos de reseñas
np.random.seed(42)
n = 300
reseñas = pd.DataFrame({
    'claridad': np.random.uniform(1, 5, n),'calidad': np.random.uniform(1, 5, n), 'precio': np.random.uniform(1, 5, n),
    'entrega': np.random.uniform(1, 5, n),'satisfaccion': np.random.uniform(1, 5, n)
})
reseñas['sentimiento'] = np.random.choice([0, 1], size=n) ### Variable objetivo simulada (0 = negativa, 1 = positiva)
X = reseñas.drop('sentimiento', axis=1) ### Separar variables
y = reseñas['sentimiento']
pca = PCA(n_components=2) ### Reduccion con PCA
X_pca = pca.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.3, random_state=42) ### Dividimos en entrenamiento y prueba
log_reg = LogisticRegression() ### Clasificador lineal: Regresion Logistica
log_reg.fit(X_train, y_train)
y_pred_log = log_reg.predict(X_test)
acc_log = accuracy_score(y_test, y_pred_log)
svm_rbf = SVC(kernel='rbf') ### Clasificador no lineal: SVM con kernel RBF
svm_rbf.fit(X_train, y_train)
y_pred_svm = svm_rbf.predict(X_test)
acc_svm = accuracy_score(y_test, y_pred_svm)
print("\nExactitud Regresion Logistica:", round(acc_log, 3))
print("Exactitud SVM (RBF):", round(acc_svm, 3), "\n")
### Visualizacion
plt.figure(figsize=(8,5))
plt.scatter(X_test[:,0], X_test[:,1], c=y_pred_log, cmap='coolwarm', alpha=0.6)
plt.title('Clasificacion con Regresion Logistica (Lineal)')
plt.xlabel('Componente 1'); plt.ylabel('Componente 2')
plt.show()
plt.figure(figsize=(8,5))
plt.scatter(X_test[:,0], X_test[:,1], c=y_pred_svm, cmap='viridis', alpha=0.6)
plt.title('Clasificacion con SVM RBF (No Lineal)')
plt.xlabel('Componente 1'); plt.ylabel('Componente 2')
plt.show()