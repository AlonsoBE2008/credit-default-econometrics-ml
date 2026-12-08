# Riesgo de crédito y mora grave a dos años

Proyecto de econometría aplicada y aprendizaje automático con los datos de **Give Me Some Credit**. Compara un modelo Logit para interpretar los factores asociados con la mora y un modelo LightGBM para mejorar la predicción y evaluar su efecto sobre una decisión de crédito.

## Pregunta económica

¿Qué características financieras se asocian con la probabilidad de mora grave durante los próximos dos años? ¿Cuánto puede reducirse el costo de aprobar a solicitantes que incurren en mora y rechazar a quienes habrían pagado al sustituir una regla tradicional por una política basada en el riesgo estimado?

## Datos y metodología

La variable objetivo es `SeriousDlqin2yrs`. De los 150.000 registros etiquetados, 120.009 se destinaron al entrenamiento y 29.991 a la validación. La mora grave representa el 6,69 % del entrenamiento. La partición agrupa perfiles con predictores idénticos para evitar que queden repartidos entre entrenamiento y validación. Las medianas de imputación y los topes para el ratio de endeudamiento y la utilización del crédito se estiman en entrenamiento. [Exploración y limpieza](notebooks/01_eda_limpieza.ipynb)

- **Logit con errores estándar robustos HC1.** Estima la probabilidad de mora con 15 predictores y presenta efectos marginales promedio e intervalos de confianza del 95 %. Un atraso adicional de 90 días o más se asocia con un aumento promedio de **3,25 puntos porcentuales** en la probabilidad estimada de mora grave (IC 95 % de 2,99 a 3,50 puntos porcentuales). [Modelo econométrico](notebooks/02_econometria_logit.ipynb)
- **LightGBM + SHAP.** Modela relaciones no lineales e interacciones mediante árboles de decisión. SHAP permite examinar la contribución de cada variable a las predicciones, tanto en conjunto como para solicitudes individuales. Las curvas ROC y de precisión-exhaustividad comparan la capacidad predictiva de los modelos. La simulación traduce sus puntajes en decisiones de aprobación o rechazo. [Modelo predictivo y simulación](notebooks/03_ml_lightgbm_shap.ipynb)

## Resultados

Las métricas AUC corresponden a la validación. La pérdida total y el ahorro corresponden a la simulación de políticas de crédito. [Curvas de validación y tabla de costos guardadas](notebooks/03_ml_lightgbm_shap.ipynb)

| Modelo o política | AUC-ROC | PR-AUC | Pérdida total (unidades de costo) | Ahorro frente a la regla tradicional |
| --- | ---: | ---: | ---: | ---: |
| Regla tradicional | — | — | 2.872 | Referencia |
| Logit (HC1) | 0,8544 | 0,3869 | 1.589 | 44,67 % |
| **LightGBM + SHAP** | **0,8664** | **0,4055** | **1.531** | **46,69 %** |

El ahorro se calcula como la diferencia entre el costo de la regla tradicional y el costo de cada modelo, dividida por el costo de la regla tradicional. En la simulación, LightGBM aprobó a 35 solicitantes morosos menos que Logit (202 frente a 237) y rechazó a 117 buenos pagadores más (521 frente a 404). El saldo fue una reducción adicional de 58 unidades de costo.

## Estructura del repositorio

| Ruta | Contenido |
| --- | --- |
| [`notebooks/01_eda_limpieza.ipynb`](notebooks/01_eda_limpieza.ipynb) | Exploración, partición y preparación de datos. |
| [`notebooks/02_econometria_logit.ipynb`](notebooks/02_econometria_logit.ipynb) | Logit, diagnóstico de colinealidad y efectos marginales con HC1. |
| [`notebooks/03_ml_lightgbm_shap.ipynb`](notebooks/03_ml_lightgbm_shap.ipynb) | LightGBM, comparación predictiva, SHAP y simulación de costos. |
| [`src/features.py`](src/features.py) | Lectura de CSV, partición por perfiles y transformación de predictores. |
| `data/raw/` | Archivos originales del conjunto de datos, excluidos de Git. |
| `data/processed/` | Particiones de entrenamiento, validación y prueba, excluidas de Git. |
| [`requirements.txt`](requirements.txt) | Dependencias directas de Python. |

Para instalar las dependencias en un entorno de Python, ejecuta `python -m pip install -r requirements.txt` desde la raíz del repositorio.
