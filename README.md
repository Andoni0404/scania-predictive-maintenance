# Mantenimiento predictivo del componente X · SCANIA

Analítica de datos para la Industria · Universidad de Deusto · Curso 2026-2027
**Grupo 1:** Andoni Garrido, Jon Larrañaga y Jon Vargas

> **¿Se puede anticipar, con los datos que registra un camión, si su componente X va a necesitar una reparación en las próximas 48 unidades de tiempo, y avisar con el menor coste posible?**

El proyecto cubre el ciclo completo: ingesta y limpieza de 1,1 M de lecturas, análisis exploratorio, ingeniería de características, modelos supervisados y no supervisados, evaluación con la matriz de costes de Scania, una **API de predicción con BentoML** y una **app interactiva con Streamlit**.

## Resultados principales

| | |
|---|---|
| **Ahorro en test** frente a no avisar nunca | **31 %** (IC 95 %: 19-40 %) con un Random Forest binario |
| **ROC-AUC en test** | 0,70 (IC 95 %: 0,66-0,74) |
| **Semáforo** | En rojo falla el 11,3 % de los camiones (4 veces la media); en verde, el 1,5 % |
| **Perfiles de uso** (K-Means) | Uso intenso con el motor caliente (80 % de la flota): 10,9 % de reparaciones; uso ligero y en frío: 4,6 %. Con uso intenso el componente falla antes |
| **API** | Reproduce exactamente los notebooks (diferencia < 0,0001) y responde en milisegundos por camión |

Hallazgos que conviene conocer:
- **La señal está en *quién* es el camión, no en *cuándo* va a fallar:** los que fallan usan más el motor y lo tienen más tiempo caliente durante toda su vida, pero apenas cambian justo antes del fallo. Por eso el modelo es binario (fallo en las próximas 48 time_step sí/no) y el de 5 clases queda como trabajo futuro.
- **Se detectaron y evitaron dos atajos** que inflaban los resultados en entrenamiento: la duración del historial (03_eda, A8) y `time_step` (05_modelado: AUC 0,60 → 0,70 en validación al quitarlo).
- **Con la matriz de Scania el mínimo coste avisa a cerca de la mitad de la flota** (avisar de más cuesta 7-10; no avisar, 200-500). La app permite elegir el punto de operación según la capacidad del taller.

## Nombres ilustrativos

Scania publica las variables anonimizadas (`171_0`, `459_15`, `Spec_7`…). Para que los gráficos y la app se lean mejor, `src/nombres.py` les da **nombres, rangos y unidades ilustrativos** (p. ej. `459` → "Temp. refrigerante"), con el consentimiento del profesor. **No son el significado real**: los datos y los modelos usan siempre los IDs originales y las conclusiones se apoyan en el comportamiento de cada variable, no en su nombre.

## Dataset

*SCANIA Component X Dataset* (v3), Scania CV AB y Universidad de Estocolmo, licencia CC BY 4.0.
Descarga: https://doi.org/10.5878/bnh5-ka77

Los datos no se suben al repositorio (1,5 GB). Copia los 9 CSV en `data/raw/`:
`{train,validation,test}_operational_readouts.csv`, `{train,validation,test}_specifications.csv`, `train_tte.csv`, `validation_labels.csv`, `test_labels.csv`.

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

## Cómo reproducirlo todo

Desde la raíz del repo, en este orden:

| Paso | Qué hacer | Genera |
|---|---|---|
| 1 | `python -m src.data` (o el notebook `01_ingesta`) | `data/processed/*.parquet` (CSV unidos y validados) |
| 2 | Notebook `02_limpieza` | Datos limpios y `models/cleaner.json` (limpieza ajustada en train) |
| 3 | Notebook `03_eda` | Figuras `reports/figures/eda_*` y tablas `data/processed/eda/` |
| 4 | Notebook `04_caracteristicas` | `data/processed/modelo/{train,validation,test}.parquet`, `models/seleccion_eda.json` |
| 5 | Notebook `05_modelado` | `models/modelo_final.joblib` (Pipeline + umbrales + semáforo) |
| 6 | Notebook `06_evaluacion` | Resultados en test (una sola vez) |
| 7 | Notebook `07_perfiles` | Perfiles de uso (K-Means + PCA) |
| 8 | `python -m service.guardar_modelo` | Modelo empaquetado en el *model store* de BentoML |
| 9 | `bentoml serve service.service:PrediccionComponenteX` | API en http://localhost:3000 (Swagger) |
| 10 | `python -m service.probar_api` *(con la API arrancada)* | Comprueba que la API reproduce los notebooks y crea CSV de ejemplo |
| 11 | `streamlit run app/app.py` *(con la API arrancada)* | App en http://localhost:8501 |

En Windows conviene arrancar BentoML con `$env:BENTOML_DO_NOT_TRACK="true"` para desactivar la telemetría.

## Notebooks

| Notebook | Contenido |
|---|---|
| `01_ingesta` | Carga de los 9 CSV, validación de esquemas y conversión a Parquet |
| `02_limpieza` | Reinicios de la ECU, saltos imposibles, imputación y categorías raras; limpieza ajustada solo en train |
| `03_eda` | Estructura del dataset, variables acumuladas, especificaciones, supervivencia, qué cambia en los camiones que fallan (hipótesis H1-H4), PCA |
| `04_caracteristicas` | Ritmos, forma de los histogramas, variables relativas al propio camión y a su aplicación; cortes al azar en train para imitar validación y test; normalización y codificación |
| `05_modelado` | Regresión logística, Random Forest y XGBoost con validación cruzada agrupada por camión; descarte de atajos; umbral de mínimo coste; capacidad del taller; reducción de características y ajuste de hiperparámetros |
| `06_evaluacion` | Evaluación única en test: coste, métricas, matrices de confusión, ROC, semáforo, intervalos de confianza (bootstrap), tiempos y paso a producción |
| `07_perfiles` | Aprendizaje no supervisado: K-Means (codo y silhouette) y PCA; tasa de fallo y supervivencia por perfil de uso; revisión preventiva recomendada |

## API (BentoML)

`service/service.py` recibe las **lecturas en bruto** de uno o varios camiones y sus especificaciones, y aplica el mismo flujo que los notebooks: limpieza → características → modelo → semáforo.

| Endpoint (POST) | Entrada | Salida |
|---|---|---|
| `/info` | — | Modelo, umbrales, cortes del semáforo y columnas que espera |
| `/predecir` | JSON: `{"lecturas": [...], "especificaciones": [...]}` | Por camión: probabilidad de fallo, semáforo, nivel de riesgo y acción recomendada |
| `/predecir_csv` | Dos ficheros CSV con el formato de Scania | Lo mismo |

## App (Streamlit)

| Página | Qué permite |
|---|---|
| Inicio | Resumen del problema y de los resultados |
| Exploración de la flota | Distribución de cada variable por camiones reparados y no reparados, correlaciones y tasa de fallo por especificación, con filtros |
| Fallos en el tiempo | Curvas de supervivencia por grupos y evolución de las variables antes del fallo |
| Perfiles de uso | K-Means interactivo (K y variables a elegir) con silhouette, PCA y tasa de fallo por perfil |
| Entrenar y comparar modelos | Entrenar Random Forest, XGBoost o regresión logística con los parámetros elegidos y compararlos con el coste de Scania |
| ¿A cuántos camiones avisar? | Coste, fallos detectados y avisos según la capacidad del taller; semáforo |
| Predicción (API) | Subir las lecturas de uno o varios camiones y obtener su riesgo a través de la API de BentoML |

## Estructura del repositorio

```
data/raw/          CSV originales (fuera de git)
data/processed/    Parquet, tablas del EDA y características del modelo (fuera de git)
notebooks/         01_ingesta … 07_perfiles
src/
  data.py          Rutas, carga de datos, columnas y matriz de costes de Scania
  cleaning.py      Limpieza (Cleaner, ajustada en train y guardada en JSON)
  eda.py           Funciones del análisis exploratorio
  features.py      Ingeniería de características (compartida por notebooks, API y app)
  evaluacion.py    Coste de Scania, métricas, gráficos y tiempos
  nombres.py       Nombres, rangos y unidades ilustrativos de las variables
models/            Artefactos entrenados (fuera de git)
service/           API de BentoML (service.py, guardar_modelo.py, probar_api.py, bentofile.yaml, ejemplos/)
app/               App de Streamlit (app.py)
reports/figures/   Figuras generadas por los notebooks
```
