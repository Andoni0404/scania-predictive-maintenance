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

- 🎯 **La señal está en *quién* es el camión, no en *cuándo* va a fallar.** Los que fallan usan más el motor y lo tienen más tiempo caliente durante toda su vida, pero apenas cambian justo antes del fallo. Lo confirma una **red recurrente (GRU) optimizada con Optuna** que lee las lecturas una a una: empata con el Random Forest y tampoco detecta mejor los fallos inminentes. Por eso el modelo es binario (¿fallo en las próximas 48 time_step?) y el de 5 clases queda como trabajo futuro.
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

## 🎯 El problema

Un camión parado por una avería imprevista cuesta mucho más que una revisión planificada: grúa, carga retrasada, taller de urgencia. El **mantenimiento predictivo** usa los datos que el propio camión registra para avisar *antes* de que algo falle. Scania ha publicado datos reales de un componente del motor, anonimizado como **componente X**, y plantea el reto de predecir en qué ventana de tiempo está cada camión respecto a su próxima reparación.

**Lo que decide si un modelo es bueno no es la exactitud, sino el coste.** Scania define una matriz de costes en la que no avisar de un fallo es entre 20 y 70 veces más caro que avisar de más:

| Real \ Predicho | 0 (> 48) | 1 (48-24) | 2 (24-12) | 3 (12-6) | 4 (< 6) |
|---|:---:|:---:|:---:|:---:|:---:|
| **0** · más de 48 time_step para el fallo | 0 | 7 | 8 | 9 | 10 |
| **1** · entre 48 y 24 | 200 | 0 | 7 | 8 | 9 |
| **2** · entre 24 y 12 | 300 | 200 | 0 | 7 | 8 |
| **3** · entre 12 y 6 | 400 | 300 | 200 | 0 | 7 |
| **4** · menos de 6 | 500 | 400 | 300 | 200 | 0 |

Por debajo de la diagonal están los avisos tardíos o inexistentes (caros); por encima, los avisos de más o antes de tiempo (baratos). La referencia que hay que batir es **no avisar nunca**: 56.100 de coste en test. Por eso un modelo con un 97 % de exactitud puede ser inútil (el que nunca avisa la tiene) y uno que avisa de más puede ser muy bueno.

## 🗂️ Los datos

*SCANIA Component X Dataset* (Scania CV AB y Universidad de Estocolmo, CC BY 4.0), publicado con el artículo de Kharazian et al. (2025) en *Scientific Data*.

| Fichero | Contenido |
|---|---|
| **Lecturas operativas** | Lecturas periódicas de cada camión (1,1 M en train): **8 contadores** acumulados y **6 histogramas** acumulados (105 columnas en total), con `time_step` como tiempo de uso del componente |
| **Especificaciones** | 8 características de configuración del camión (`Spec_0`…`Spec_7`), categóricas |
| **Etiquetas** | En train: tiempo hasta el final de la observación y si hubo reparación (los que no, están **censurados**). En validación y test: la clase 0-4 de la **última lectura**, con cada camión cortado en un punto al azar |

| | Camiones | Con reparación o fallo próximo |
|---|---:|---:|
| Train | 23.550 | 9,6 % reparados |
| Validación | 5.046 | 2,7 % con fallo en < 48 time_step |
| Test | 5.045 | 2,8 % con fallo en < 48 time_step |

Las variables están **anonimizadas**: no se sabe qué mide cada contador ni histograma. El desbalance es fuerte y los datos están censurados, dos de las dificultades típicas de los datos industriales reales.

---

## 🧪 Hipótesis del proyecto

Las hipótesis se plantearon en la entrega E3, antes de ver los datos, y se contrastan en los notebooks:

| # | Hipótesis | Resultado | Evidencia |
|:---:|---|:---:|---|
| **H1** | Los camiones que fallan acumulan uso más rápido | ✅ **Se confirma**<br><sub>efecto pequeño</sub> | 6 de 8 contadores crecen más rápido (δ de Cliff 0,20-0,31). Con uso intenso hay 2,4 veces más reparaciones y el componente falla antes (`03_eda` B3, `07_perfiles`) |
| **H2** | Antes del fallo, el uso se desplaza a los intervalos extremos de los histogramas | 🟡 **Parcialmente** | El uso se desplaza hacia condiciones **más exigentes** (aceite y refrigerante más calientes, más rpm), no a ambos extremos salvo en la velocidad; efectos pequeños (`03_eda` B3) |
| **H3** | Las variables de tendencia predicen mejor que los acumulados | ❌ **No se confirma** | Los camiones que fallan son distintos durante todo el periodo, pero apenas cambian al acercarse al fallo; el modelo detecta igual los fallos cercanos que los lejanos. Ni una red recurrente que lee las últimas 16 lecturas encuentra la señal: empata con el RF y no destaca en los fallos inminentes (`03_eda` B4, `06_evaluacion`, `08_secuencias`) |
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
<td width="50%"><img src="reports/figures/08_h3_validacion.png" alt="H3 refuerzo"><p align="center"><sub><b>H3 (prueba fuerte)</b> · Ni la red recurrente detecta mejor los fallos inminentes: los tres modelos, casi iguales en cada clase</sub></p></td>
</tr>
</table>

---

## 🛠️ Metodología y decisiones clave

| Decisión | Por qué |
|---|---|
| **Todas las particiones se separan por camión** (validación cruzada con `StratifiedGroupKFold`) | Las lecturas de un mismo camión se parecen mucho: si un camión está en entrenamiento y en validación a la vez, el modelo acierta por haberlo memorizado |
| **Train se corta en puntos al azar** (5 cortes por camión para la clase 0 y todas las filas cercanas al fallo) | Validación y test muestran a cada camión cortado al azar; train tiene que parecerse a lo que el modelo verá después |
| **Se quitan las variables que delatan cómo se construyó train**: duración del historial, número de lecturas y `time_step` | En train, "historial corto" o "lectura tardía" equivalen a "fallo", pero en validación no. Con `time_step` el AUC en la CV de train era 0,86 y en validación 0,60; sin él, 0,79 y 0,70 |
| **Modelo binario** (¿fallo en las próximas 48 time_step?) en lugar de 5 clases | El EDA no encontró señal de *cuándo* falla (H3); separar las ventanas de 6, 12 o 24 time_step sería casi aleatorio |
| **El umbral se elige para minimizar el coste de Scania**, en validación | Con un 2,7 % de fallos, el umbral de 0,5 no tiene sentido; avisar se traduce a la clase 4, la opción más prudente con esta matriz |
| **Test se usa una sola vez** (`06_evaluacion`), con los puntos de operación fijados antes | Si se elige el modelo mirando test, el resultado final sale optimista |
| **Sin búsqueda intensiva de hiperparámetros** (8 combinaciones) | Con 137 fallos en validación, las diferencias entre configuraciones parecidas son ruido |

**Características (`04_caracteristicas`, 137 en el modelo final):** ritmo de cada contador (de toda la vida y de las últimas 5 lecturas), forma de cada histograma (proporciones, centro y entropía, y su cambio reciente), ritmo relativo al propio historial y a los camiones de la misma aplicación, y especificaciones (one-hot). Se descartan las redundantes (ρ ≥ 0,96 o V de Cramér ≥ 0,82) y los intervalos casi vacíos.

### Modelos comparados (validación)

| Modelo | Coste | Ahorro frente a no avisar | ROC-AUC | Fallos detectados |
|---|---:|---:|---:|---:|
| No avisar nunca | 57.400 | — | — | 0 % |
| Regresión logística (con `time_step`, atajo) | 40.263 | 30 % | 0,60 | 76 % |
| Regresión logística | 36.075 | 37 % | 0,70 | 65 % |
| XGBoost | 33.967 | 41 % | 0,72 | 71 % |
| **Random Forest** (elegido) | **33.565** | **42 %** | **0,73** | **84 %** |
| Random Forest con 40 variables | 35.050 | 39 % | 0,71 | — |
| Random Forest ajustado (8 combinaciones) | 33.904 | 41 % | 0,74 | — |
| Red recurrente GRU, 16 lecturas (Optuna, 3 semillas) | 34.067 | 41 % | 0,73 | 79 % |
| Red con 1 lectura (control) | 35.481 | 38 % | 0,71 | 81 % |

Random Forest y XGBoost empatan en la práctica (402 de diferencia, menos que un fallo sin avisar) y superan a la logística. Se elige el Random Forest por ir ligeramente por delante y ser más fácil de explicar. Reducir variables o ajustar hiperparámetros no mejora el coste de forma significativa. En **test**, el modelo elegido ahorra un **31 %** (IC 95 %: 19-40 %): validación era optimista en unos 10 puntos, como es de esperar cuando se eligen ahí el modelo y el umbral.

**Red neuronal de secuencias (`08_secuencias`).** Como prueba más exigente de la H3, una GRU lee las últimas 16 lecturas de cada camión (ritmos y forma del uso entre lecturas, sin `time_step`). Optuna ajusta sus hiperparámetros sobre un 20 % de los camiones de train, nunca sobre validación, y llega a una **meseta** (las 10 mejores combinaciones, en 0,858-0,859). La red **empata con el Random Forest** sin ninguna variable hecha a mano, y supera a la misma red viendo solo la última lectura en las 3 semillas (+0,017 de AUC). La evolución reciente aporta algo, pero no anticipa el fallo inminente. En test ahorra un 35 % frente al 31 % del RF, pero la diferencia no es significativa (IC 95 % de la diferencia de coste: −6.416 a +1.983). **El Random Forest sigue siendo el modelo final:** el modelo se elige en validación, y ahí empatan.

<p align="center">
<img src="reports/figures/05_capacidad.png" width="80%" alt="Coste y fallos detectados según el porcentaje de flota avisada">
<br><sub>Cuantos más camiones se revisan, más fallos se detectan; el coste baja hasta cerca de la mitad de la flota y después vuelve a subir</sub>
</p>

---

## 💡 Recomendaciones para Scania

1. **Usar el semáforo para ordenar las revisiones** según la capacidad del taller: atender primero los rojos (en ellos falla el 11 % de los camiones) y naranjas; con un 23 % de la flota se cubre casi la mitad de los fallos.
2. **Revisión preventiva por perfil de uso**, además del aviso camión a camión: hacia los ~170 time_step con uso intenso y los ~280 con uso ligero, y antes en las combinaciones de más riesgo (motores Cat5 y Cat10 con uso intenso).
3. **Cerrar el ciclo con el taller:** registrar qué se encuentra en cada revisión avisada, para ajustar la matriz de costes real y, a la larga, distinguir modos de fallo.
4. **Reentrenar periódicamente y vigilar la deriva de los datos**: nuevas aplicaciones, rutas o normativa cambian el uso de la flota.

## ⚠️ Limitaciones y trabajo futuro

- **La señal es débil:** ROC-AUC de 0,70 y solo un 4-6 % de los avisos acaban en fallo. Con esta matriz de costes compensa, pero un taller tendría que asumir muchas revisiones sin hallazgo.
- **Variables anonimizadas:** los nombres de la app son ilustrativos, así que las conclusiones se apoyan en el comportamiento de las variables, no en su significado físico.
- **No hay modos de fallo:** el dataset solo registra "reparación del componente X", así que se puede decir *qué* camiones tienen riesgo, no *por qué* fallan. Las posibles causas quedan como hipótesis para validar con el taller.
- **Pocos fallos en validación y test** (~140): las métricas tienen intervalos de confianza amplios.
- **El techo lo ponen los datos, no el modelo:** un Random Forest y una red recurrente optimizada llegan al mismo AUC (0,73 en validación). Para anticipar *cuándo* falla haría falta otra información: sensores del propio componente, lecturas más frecuentes o datos de taller.
- **Trabajo futuro:** modelos de supervivencia (por ejemplo, Cox o *random survival forests*) para estimar el tiempo hasta el fallo, explicación por camión (SHAP) en la app y validación con datos de taller.
- **Para llevarlo a producción:** puntuar la flota automáticamente cada noche (sin subir CSV), desplegar la API en un contenedor (`bentoml containerize`), vigilar la deriva de los datos, guardar el historial de avisos con lo que encontró el taller para recalibrar, y añadir usuarios y permisos.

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
    E --> K[08 Secuencias<br>GRU + Optuna]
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
<td width="50%"><img src="reports/figures/app_inicio.jpg" alt="Inicio de la app"><p align="center"><sub><b>Inicio</b><br>El menú separa la operación (taller) del análisis</sub></p></td>
<td width="50%"><img src="reports/figures/app_lista_revision.jpg" alt="Lista de revisión"><p align="center"><sub><b>Predicción y lista de revisión</b><br>La API puntúa la flota y el taller elige cuántos camiones revisar</sub></p></td>
</tr>
<tr>
<td width="50%"><img src="reports/figures/app_capacidad.jpg" alt="Capacidad del taller"><p align="center"><sub><b>¿A cuántos camiones avisar?</b><br>Coste y fallos detectados según la capacidad del taller</sub></p></td>
<td width="50%"><img src="reports/figures/app_perfiles.jpg" alt="Perfiles de uso"><p align="center"><sub><b>Perfiles de uso</b><br>K-Means interactivo con silhouette y PCA</sub></p></td>
</tr>
</table>

La app separa a sus **dos usuarios**: el bloque de **operación** es lo que usaría un jefe de taller y lo que se desplegaría junto con la API; el de **análisis** sirve para entender y mejorar el modelo.

| Bloque | Página | Qué permite |
|---|---|---|
| | 🏠 Inicio | Resumen del problema, de los resultados y de cómo se usa la app |
| **Operación** (taller) | 🔮 Predicción y lista de revisión | Subir las lecturas en bruto de la flota; la API de BentoML devuelve la probabilidad, el semáforo y la acción de cada camión. El taller indica **cuántos camiones puede revisar** y la app marca los de más riesgo, estima los fallos esperados entre ellos y descarga la **lista de revisión** |
| | 🚦 ¿A cuántos camiones avisar? | Coste, fallos detectados y avisos según la capacidad del taller, y qué significa cada color del semáforo |
| **Análisis** (datos) | 🔎 Exploración de la flota | Distribución de cada variable en camiones reparados y no reparados, correlaciones y tasa de fallo por especificación, con filtros |
| | ⏱️ Fallos en el tiempo | Curvas de supervivencia por grupos y evolución de las variables antes del fallo |
| | 🧩 Perfiles de uso | K-Means interactivo (K y variables a elegir) con silhouette, PCA y tasa de fallo por perfil |
| | 🤖 Entrenar y comparar modelos | Entrenar Random Forest, XGBoost o regresión logística con los hiperparámetros elegidos y con opciones de **ingeniería de características** (escalado, PCA, selección de variables, con o sin `time_step` y con o sin tendencia reciente); ver coste, precision, recall, F1, matriz de confusión, curva ROC y umbral, y comparar todos los entrenados. Incluye los resultados de la red neuronal de secuencias (08) |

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
| 8 | Notebook `08_secuencias` *(opcional, unos 45 min en CPU)* | Red recurrente (GRU + Optuna) y `models/red_secuencias.pt` |
| 9 | `python -m service.guardar_modelo` | Modelo empaquetado en el *model store* de BentoML |
| 10 | `bentoml serve service.service:PrediccionComponenteX` | API en http://localhost:3000 (documentación Swagger) |
| 11 | `python -m service.probar_api` *(con la API arrancada)* | Comprueba la reproducibilidad y crea CSV de ejemplo |
| 12 | `streamlit run app/app.py` *(con la API arrancada)* | App en http://localhost:8501 |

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
| `08_secuencias` | Red recurrente (GRU) sobre las últimas 16 lecturas, hiperparámetros con Optuna, control con una sola lectura y 3 semillas; prueba fuerte de la H3 y comparación con el Random Forest en validación y test |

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
notebooks/         01_ingesta … 08_secuencias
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


## 📚 Referencias

- Kharazian, Z., Lindgren, T., Magnússon, S., Steinert, O. y Andersson Reyna, O. (2025). *SCANIA Component X dataset: a real-world multivariate time series dataset for predictive maintenance.* Scientific Data, 12. https://doi.org/10.1038/s41597-025-04802-6
- Dataset: https://doi.org/10.5878/bnh5-ka77 (Swedish National Data Service, CC BY 4.0)

<div align="center">
<sub>Datos: SCANIA Component X Dataset, © Scania CV AB y Universidad de Estocolmo, CC BY 4.0.</sub>
</div>
