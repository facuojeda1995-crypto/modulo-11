Pre-entrega 11: Modelado y Evaluación de Clasificación (E-commerce Churn)

Descripción del problema y dataset

En este trabajo práctico se desarrolla un flujo de clasificación binaria para predecir el abandono de clientes (Churn) en una plataforma de comercio electrónico, aplicando los contenidos del Módulo 11 (ML Lab II: Modelado y Métricas) de Data Science II.

Variable objetivo (Churn): 0 indica que el cliente permanece activo / no abandona y 1 indica que el cliente abandona el servicio.

Dataset: data_ecommerce_customer_churn.csv, compuesto por 3.941 registros y 11 columnas, con un 17,10 % de casos positivos (Churn = 1) y 82,90 % de casos negativos (Churn = 0). Presenta valores faltantes en variables numéricas como Tenure (194 nulos), WarehouseToHome (169 nulos) y DaySinceLastOrder (213 nulos), además de variables categóricas como PreferedOrderCat y MaritalStatus.

División Train / Test (80/20) y control de data leakage: El conjunto se divide en 80 % entrenamiento (3.152 filas) y 20 % prueba (789 filas) mediante train_test_split estratificado (stratify=y, random_state=42) antes de ajustar cualquier imputador, escalador, codificador o modelo. De este modo se evita la filtración de información desde el conjunto de prueba y se mantiene X_test / y_test aislado hasta la evaluación final.

Detección de sobreajuste (overfitting): Contrastar el puntaje promedio en validación cruzada (best_score_) frente al desempeño obtenido en X_test —y comparar los resultados entre cv=3 y cv=5— permite verificar si el modelo generaliza de forma estable o si está memorizando el entrenamiento.

Arquitectura del flujo de trabajo

Carga y partición estratificada (80/20): Lectura de data_ecommerce_customer_churn.csv, revisión de nulos y distribución de clases, y separación en train y test previa al preprocesamiento.

Preprocesamiento reproducible (ColumnTransformer + Pipeline):

Variables numéricas: imputación por mediana (SimpleImputer(strategy="median")) seguida de escalado (StandardScaler()).

Variables categóricas: imputación por moda (SimpleImputer(strategy="most_frequent")) seguida de codificación one-hot (OneHotEncoder(handle_unknown="ignore")).

Modelado y ajuste de hiperparámetros (GridSearchCV):

Entrenamiento de un modelo base (LogisticRegression) como referencia inicial (baseline).

Búsqueda de hiperparámetros sobre RandomForestClassifier con una rejilla ampliada de 18 combinaciones (n_estimators: [100, 200], max_depth: [None, 8, 15], min_samples_split: [2, 5, 10]), optimizando scoring="f1", utilizando paralelización con n_jobs=-1 y comparando cv=3 frente a cv=5.

Evaluación en Test y Matriz de Confusión: Cálculo de Accuracy, Precision, Recall, F1-Score y classification_report sobre el conjunto de prueba, junto con la visualización de la Matriz de Confusión mediante un mapa de calor.

Persistencia y verificación post-guardado: Exportación del mejor pipeline con joblib.dump() y comprobación inmediata recargándolo con joblib.load() para verificar que las predicciones sobre X_test coinciden exactamente.

Análisis de negocio para Churn: Interpretación de las métricas según el impacto económico de los falsos negativos y falsos positivos en la retención de clientes.

Requisitos y paso a paso para ejecutar el notebook

Opción A: Ejecución en Google Colab

Descarga o ten a mano los archivos modelado_metricas.ipynb y data_ecommerce_customer_churn.csv.

Ingresa a Google Colab y sube modelado_metricas.py (pestaña Subir).

Abre el panel izquierdo Archivos (ícono de carpeta) y sube data_ecommerce_customer_churn.csv al directorio de trabajo (/content/). Si lo colocas en otra carpeta, actualiza CSV_PATH en la celda correspondiente.

Instala o verifica las librerías necesarias ejecutando en una celda:

!pip install -q pandas numpy scikit-learn matplotlib seaborn joblib



Ejecuta todas las celdas en orden (Entorno de ejecución > Ejecutar todas) y verifica que no aparezcan errores ni advertencias críticas.

Opción B: Ejecución en terminal local

Clona tu repositorio público de GitHub y entra a la carpeta del proyecto desde la terminal:

git clone <URL_DE_TU_REPOSITORIO>
cd <NOMBRE_DE_LA_CARPETA>



Asegúrate de que modelado_metricas.py y data_ecommerce_customer_churn.csv estén en el directorio de trabajo (y de contar con un .gitignore adecuado para Python).

Crea y activa un entorno virtual (opcional pero recomendado):

python -m venv .venv
# En Linux / macOS:
source .venv/bin/activate
# En Windows (PowerShell):
.venv\Scripts\Activate.ps1



Instala las dependencias requeridas:

pip install pandas numpy scikit-learn matplotlib seaborn joblib jupyter



Inicia Jupyter Notebook o JupyterLab y ejecuta las celdas en orden:

jupyter notebook modelado_metricas.ipynb



Resumen de resultados e impacto en el negocio (Churn)

Comparativa de modelos y validación cruzada (scoring="f1", n_jobs=-1, 18 combinaciones):

Baseline (LogisticRegression en Test): Accuracy = 0,8745, Precision = 0,7195, Recall = 0,4370, F1-Score = 0,5438.

RandomForestClassifier (cv=3, 24,09 s): best_score_ (F1 promedio en CV) = 0,7588; en Test: Accuracy = 0,9341, Precision = 0,8879, Recall = 0,7037, F1-Score = 0,7851.

RandomForestClassifier (cv=5, 30,65 s): best_score_ (F1 promedio en CV) = 0,7736; en Test: Accuracy = 0,9366, Precision = 0,8972, Recall = 0,7111, F1-Score = 0,7934.

Matriz de Confusión en Test (789 clientes con el modelo cv=5):

Verdaderos Negativos (TN): 643 clientes activos correctamente identificados.

Falsos Positivos (FP): 11 clientes activos marcados como riesgo de baja.

Falsos Negativos (FN): 39 clientes que abandonaron y no fueron detectados a tiempo.

Verdaderos Positivos (TP): 96 clientes en riesgo de baja detectados correctamente.

Control de sobreajuste: La cercanía entre best_score_ (0,7736 en cv=5) y el F1-Score en test (0,7934), junto con la estabilidad de las métricas entre cv=3 y cv=5, indica un ajuste equilibrado sin indicios severos de sobreajuste.

Impacto en el negocio (Churn): En un escenario de abandono de clientes, los Falsos Negativos (FN) son especialmente costosos porque representan clientes que se dan de baja sin que el negocio active a tiempo una acción de retención (como un beneficio, seguimiento o mejora de experiencia), perdiendo ingresos recurrentes y valor de vida del cliente (LTV). Los Falsos Positivos (FP) implican dirigir una acción preventiva a un cliente que iba a quedarse, lo que suele tener un costo menor que perder un cliente. Por ello, Recall es fundamental para captar la mayor cantidad posible de bajas potenciales, y F1-Score permite mantener un equilibrio sano con la Precision para no encarecer en exceso las campañas de retención.
