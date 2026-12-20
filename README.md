<div align="center">

# 🚚 Mantenimiento predictivo del componente X

### SCANIA Component X Dataset · Analítica de datos para la Industria

**Universidad de Deusto · Curso 2026-2027 · Grupo 1**
Andoni Garrido · Jon Larrañaga · Jon Vargas

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-comparado-189FDD)
![BentoML](https://img.shields.io/badge/BentoML-API-000000)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Licencia datos](https://img.shields.io/badge/datos-CC%20BY%204.0-lightgrey)

</div>

> **¿Se puede anticipar, con los datos que registra un camión, si su componente X va a necesitar una reparación en las próximas 48 unidades de tiempo, y avisar con el menor coste posible?**

El proyecto recorre el ciclo completo de un caso real de Industria 4.0: ingesta y limpieza de **1,1 millones de lecturas** de 23.550 camiones, análisis exploratorio, ingeniería de características, modelos **supervisados y no supervisados**, evaluación con la **matriz de costes de Scania**, una **API de predicción con BentoML** y una **app interactiva con Streamlit**.

---

## 📊 Resultados en una mirada

<table>
<tr>
<td align="center" width="25%"><h2>31 %</h2>de ahorro en test<br>frente a no avisar nunca<br><sub>IC 95 %: 19-40 %</sub></td>
<td align="center" width="25%"><h2>0,70</h2>ROC-AUC en test<br><sub>IC 95 %: 0,66-0,74</sub></td>
<td align="center" width="25%"><h2>4×</h2>tasa de fallo en 🔴 rojo<br>frente a la media<br><sub>11,3 % frente a 2,8 %</sub></td>
<td align="center" width="25%"><h2>2,4×</h2>más reparaciones con<br>uso intenso que ligero<br><sub>10,9 % frente a 4,6 %</sub></td>
</tr>
</table>

<p align="center">
<img src="reports/figures/06_coste.png" width="90%" alt="De dónde sale el coste en test">
</p>

**Lo que hemos aprendido**

- 🎯 **La señal está en *quién* es el camión, no en *cuándo* va a fallar.** Los que fallan usan más el motor y lo tienen más tiempo caliente durante toda su vida, pero apenas cambian justo antes del fallo. Por eso el modelo es binario (¿fallo en las próximas 48 time_step?) y el de 5 clases queda como trabajo futuro.
- 🕳️ **Detectamos y evitamos dos atajos** que inflaban los resultados en entrenamiento: la duración del historial (EDA, A8) y `time_step`. Al quitar este último, el AUC en validación sube de 0,60 a 0,70.
- ⚖️ **Con la matriz de Scania, el mínimo coste avisa a cerca de la mitad de la flota** (avisar de más cuesta 7-10; no avisar, 200-500). Por eso la app permite elegir el punto de operación según la capacidad del taller, con un **semáforo** que ordena el riesgo.
- 🔥 **El uso intenso desgasta antes el componente**, y castiga sobre todo a ciertos motores (Cat5 y Cat10 llegan al 23-30 % de reparaciones). Recomendación: **revisión preventiva por perfil de uso** (~170 time_step con uso intenso, ~280 con uso ligero) y, entre medias, el semáforo del modelo.

<table>
<tr>
<td width="50%"><img src="reports/figures/06_semaforo.png" alt="Tasa de fallo por color del semáforo"><p align="center"><sub>El semáforo ordena bien el riesgo: de rojo a verde baja la tasa de fallo</sub></p></td>
<td width="50%"><img src="reports/figures/07_supervivencia_perfil.png" alt="Supervivencia por perfil de uso"><p align="center"><sub>Con uso intenso, el componente no solo falla más: falla antes</sub></p></td>
</tr>
</table>

---

## 🧪 Hipótesis del proyecto

Las hipótesis se plantearon en la entrega E3, antes de ver los datos, y se contrastan en los notebooks:

| # | Hipótesis | Resultado | Evidencia |
|:---:|---|:---:|---|
| **H1** | Los camiones que fallan acumulan uso más rápido | ✅ **Se confirma**<br><sub>efecto pequeño</sub> | 6 de 8 contadores crecen más rápido (δ de Cliff 0,20-0,31). Con uso intenso hay 2,4 veces más reparaciones y el componente falla antes (`03_eda` B3, `07_perfiles`) |
| **H2** | Antes del fallo, el uso se desplaza a los intervalos extremos de los histogramas | 🟡 **Parcialmente** | El uso se desplaza hacia condiciones **más exigentes** (aceite y refrigerante más calientes, más rpm), no a ambos extremos salvo en la velocidad; efectos pequeños (`03_eda` B3) |
| **H3** | Las variables de tendencia predicen mejor que los acumulados | ❌ **No se confirma** | Los camiones que fallan son distintos durante todo el periodo, pero apenas cambian al acercarse al fallo; el modelo detecta igual los fallos cercanos que los lejanos (`03_eda` B4, `06_evaluacion`) |
| **H4** | La configuración del camión influye en el riesgo | ✅ **Se confirma**<br><sub>efecto débil</sub> | Todas las especificaciones se asocian al fallo (V de Cramér ≤ 0,11), con tasas del ~2 % al ~20 %; el uso intenso castiga más a ciertos motores (`03_eda` B1, `07_perfiles` 5b) |
| **H5** | Un modelo reduce el coste frente a no avisar nunca | ✅ **Se confirma** | 31 % de ahorro en test, IC 95 %: 19-40 % (`06_evaluacion`) |

> **En una frase:** el uso y la configuración del camión influyen en el riesgo y el modelo ahorra coste, pero no hay una señal de degradación justo antes del fallo. Por eso el modelo identifica **qué** camiones tienen riesgo, no **cuándo** van a fallar, y el modelo de 5 clases (ventanas de tiempo) queda como trabajo futuro.

<table>
<tr>
<td width="50%"><img src="reports/figures/eda_B3_ritmos.png" alt="H1"><p align="center"><sub><b>H1 ✅</b> · Los que fallan usan más el motor: ritmo de cada contador, reparados frente a no reparados</sub></p></td>
<td width="50%"><img src="reports/figures/eda_B3_histogramas.png" alt="H2"><p align="center"><sub><b>H2 🟡</b> · Diferencia de uso por intervalo: más tiempo en condiciones exigentes</sub></p></td>
</tr>
<tr>
<td width="50%"><img src="reports/figures/eda_B4_precursores.png" alt="H3"><p align="center"><sub><b>H3 ❌</b> · Alineados al fallo: las líneas van separadas pero paralelas, sin una "rampa" antes del fallo</sub></p></td>
<td width="50%"><img src="reports/figures/07_perfil_x_configuracion.png" alt="H4"><p align="center"><sub><b>H4 ✅</b> · Tasa de reparación por motor y aplicación según el perfil de uso</sub></p></td>
</tr>
<tr>
<td width="50%"><img src="reports/figures/06_bootstrap.png" alt="H5"><p align="center"><sub><b>H5 ✅</b> · Ahorro en test en 2.000 remuestreos: el intervalo no toca el 0</sub></p></td>
<td width="50%"><img src="reports/figures/06_fallos_detectados.png" alt="H3 refuerzo"><p align="center"><sub><b>H3 (refuerzo)</b> · El modelo detecta por igual los fallos cercanos y los lejanos</sub></p></td>
</tr>
</table>

---

## 🔄 Cómo funciona

```mermaid
flowchart LR
    A[(9 CSV de Scania<br>lecturas · specs · etiquetas)] --> B[01 Ingesta<br>CSV → Parquet]
    B --> C[02 Limpieza<br>reinicios ECU · imputación]
    C --> D[03 EDA<br>H1-H4 · supervivencia · PCA]
    D --> E[04 Características<br>ritmos · formas · relativas]
    E --> F[05 Modelado<br>Logística · RF · XGBoost]
    F --> G[06 Evaluación<br>test · coste · bootstrap]
    D --> H[07 Perfiles<br>K-Means + PCA]
    F --> I[[BentoML<br>API /predecir]]
    I --> J[Streamlit<br>app interactiva]
    D --> J
    H --> J
```

La **API** recibe las lecturas *en bruto* de un camión y aplica exactamente el mismo flujo que los notebooks (limpieza → características → modelo → semáforo). Lo comprueba `service/probar_api.py`: la API y los notebooks coinciden con una diferencia menor que 0,0001.

---

## 🖥️ La app

<table>
<tr>
<td width="33%"><img src="reports/figures/app_capacidad.jpg" alt="Capacidad del taller"><p align="center"><sub><b>¿A cuántos camiones avisar?</b><br>Coste y fallos detectados según la capacidad del taller</sub></p></td>
<td width="33%"><img src="reports/figures/app_perfiles.jpg" alt="Perfiles de uso"><p align="center"><sub><b>Perfiles de uso</b><br>K-Means interactivo con silhouette y PCA</sub></p></td>
<td width="33%"><img src="reports/figures/app_prediccion.jpg" alt="Predicción con la API"><p align="center"><sub><b>Predicción</b><br>Sube las lecturas de un camión y la API de BentoML devuelve su riesgo</sub></p></td>
</tr>
</table>

| Página | Qué permite |
|---|---|
| 🏠 Inicio | Resumen del problema y de los resultados |
| 🔎 Exploración de la flota | Distribución de cada variable en camiones reparados y no reparados, correlaciones y tasa de fallo por especificación, con filtros |
| ⏱️ Fallos en el tiempo | Curvas de supervivencia por grupos y evolución de las variables antes del fallo |
| 🧩 Perfiles de uso | K-Means interactivo (K y variables a elegir) con silhouette, PCA y tasa de fallo por perfil |
| 🤖 Entrenar y comparar modelos | Entrenar Random Forest, XGBoost o regresión logística con los parámetros elegidos y compararlos con el coste de Scania |
| 🚦 ¿A cuántos camiones avisar? | Coste, fallos detectados y avisos según la capacidad del taller, y semáforo |
| 🔮 Predicción (API) | Subir las lecturas de uno o varios camiones y obtener su riesgo a través de BentoML |

---

## 🚀 Puesta en marcha

### 1. Instalación

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

### 2. Datos

*SCANIA Component X Dataset* (v3), Scania CV AB y Universidad de Estocolmo, licencia CC BY 4.0 → **https://doi.org/10.5878/bnh5-ka77**

Los datos no se suben al repositorio (1,5 GB). Copia los 9 CSV en `data/raw/`:
`{train,validation,test}_operational_readouts.csv`, `{train,validation,test}_specifications.csv`, `train_tte.csv`, `validation_labels.csv` y `test_labels.csv`.

### 3. Reproducirlo todo

Desde la raíz del repo, en este orden:

| Paso | Qué hacer | Genera |
|:---:|---|---|
| 1 | `python -m src.data` (o el notebook `01_ingesta`) | `data/processed/*.parquet` |
| 2 | Notebook `02_limpieza` | Datos limpios y `models/cleaner.json` |
| 3 | Notebook `03_eda` | Figuras `reports/figures/eda_*` y tablas `data/processed/eda/` |
| 4 | Notebook `04_caracteristicas` | `data/processed/modelo/*.parquet` y `models/seleccion_eda.json` |
| 5 | Notebook `05_modelado` | `models/modelo_final.joblib` (Pipeline, umbrales y semáforo) |
| 6 | Notebook `06_evaluacion` | Resultados en test (se mira una sola vez) |
| 7 | Notebook `07_perfiles` | Perfiles de uso (K-Means + PCA) |
| 8 | `python -m service.guardar_modelo` | Modelo empaquetado en el *model store* de BentoML |
| 9 | `bentoml serve service.service:PrediccionComponenteX` | API en http://localhost:3000 (documentación Swagger) |
| 10 | `python -m service.probar_api` *(con la API arrancada)* | Comprueba la reproducibilidad y crea CSV de ejemplo |
| 11 | `streamlit run app/app.py` *(con la API arrancada)* | App en http://localhost:8501 |

> 💡 En Windows, arranca BentoML tras `$env:BENTOML_DO_NOT_TRACK="true"` para desactivar la telemetría.

---

## 📓 Notebooks

| Notebook | Contenido |
|---|---|
| `01_ingesta` | Carga de los 9 CSV, validación de esquemas y conversión a Parquet |
| `02_limpieza` | Reinicios de la ECU, saltos imposibles, imputación y categorías raras; limpieza ajustada solo con train |
| `03_eda` | Estructura del dataset, variables acumuladas, especificaciones, supervivencia, qué cambia en los camiones que fallan (hipótesis H1-H4) y PCA |
| `04_caracteristicas` | Ritmos, forma de los histogramas, variables relativas al propio camión y a su aplicación; cortes al azar en train para imitar validación y test; normalización y codificación |
| `05_modelado` | Regresión logística, Random Forest y XGBoost con validación cruzada agrupada por camión; descarte de atajos; umbral de mínimo coste; capacidad del taller; reducción de características y ajuste de hiperparámetros |
| `06_evaluacion` | Evaluación única en test: coste, métricas, confusión, ROC, semáforo, intervalos de confianza (bootstrap), tiempos y paso a producción |
| `07_perfiles` | Aprendizaje no supervisado: K-Means (codo y silhouette) y PCA; tasa de fallo y supervivencia por perfil de uso; revisión preventiva |

## 🔌 API (BentoML)

| Endpoint (POST) | Entrada | Salida |
|---|---|---|
| `/info` | — | Modelo, umbrales, cortes del semáforo y columnas que espera |
| `/predecir` | JSON `{"lecturas": [...], "especificaciones": [...]}` | Por camión: probabilidad de fallo, semáforo, nivel de riesgo y acción recomendada |
| `/predecir_csv` | Dos ficheros CSV con el formato de Scania | Lo mismo |

---

## 🏷️ Nombres ilustrativos

Scania publica las variables anonimizadas (`171_0`, `459_15`, `Spec_7`…). Para que los gráficos y la app se lean mejor, `src/nombres.py` les da **nombres, rangos y unidades ilustrativos** (por ejemplo, `459` → "Temp. refrigerante"). **No son el significado real:** los datos y los modelos usan siempre los IDs originales, y las conclusiones se apoyan en el comportamiento de cada variable, no en su nombre.

## 📁 Estructura del repositorio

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
reports/figures/   Figuras generadas por los notebooks y capturas de la app
```

<div align="center">
<sub>Datos: SCANIA Component X Dataset, © Scania CV AB y Universidad de Estocolmo, CC BY 4.0.</sub>
</div>
