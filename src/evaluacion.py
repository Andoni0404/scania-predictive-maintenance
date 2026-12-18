"""Evaluación de los modelos (fase 6).

Todo se mide sobre validación o test, una fila por camión (su última lectura):

* Coste de Scania: la métrica principal del proyecto. Se compara con el baseline
  "no avisar nunca" (predecir siempre la clase 0).
* Métricas clásicas: precision, recall, F1, accuracy, balanced accuracy, error ordinal
  (RMSE entre clases), ROC-AUC y PR-AUC.
* Gráficos: matriz de confusión, curva ROC y curva de coste según el umbral.
* Tiempos de entrenamiento y de predicción.

Un modelo binario (fallo en las próximas 48 time_step sí/no) se evalúa con la misma
matriz de costes traduciendo "avisar" a la clase 4 (binario_a_clase): avisar de más
cuesta 7-10 y no avisar cuesta 200-500, así que es la traducción más prudente.
"""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from src.data import COST_MATRIX

COSTES = np.array(COST_MATRIX)          # COSTES[real, predicho]
CLASES = list(range(len(COSTES)))       # 0-4
NOMBRES_CLASE = {0: "0 (> 48)", 1: "1 (48-24)", 2: "2 (24-12)", 3: "3 (12-6)", 4: "4 (6-0)"}


# ------------------------------------------------------------------- coste

def coste_total(y_real, y_pred) -> int:
    """Suma de COSTES[real, predicho] sobre todos los camiones."""
    y_real, y_pred = np.asarray(y_real, int), np.asarray(y_pred, int)
    return int(COSTES[y_real, y_pred].sum())


def coste_baseline(y_real) -> int:
    """Coste de no avisar nunca (predecir siempre la clase 0)."""
    return coste_total(y_real, np.zeros(len(y_real), int))


def desglose_coste(y_real, y_pred) -> pd.DataFrame:
    """Cuánto coste viene de avisos de más (falsos positivos) y de fallos no avisados."""
    y_real, y_pred = np.asarray(y_real, int), np.asarray(y_pred, int)
    c = COSTES[y_real, y_pred]
    tipo = np.select([y_pred > y_real, y_pred < y_real], ["aviso de más / antes", "aviso tarde / ninguno"],
                     "acierto")
    return (pd.DataFrame({"tipo": tipo, "coste": c}).groupby("tipo")["coste"]
            .agg(camiones="size", coste="sum").sort_values("coste", ascending=False))


# ------------------------------------------------------- de modelo a clase

def binario_a_clase(aviso, clase_alerta: int = 4) -> np.ndarray:
    """Modelo binario -> clase: aviso = clase_alerta, sin aviso = 0."""
    return np.where(np.asarray(aviso).astype(bool), clase_alerta, 0)


def umbral_optimo(y_real, prob_fallo, clase_alerta: int = 4, umbrales=None):
    """Umbral de probabilidad que minimiza el coste. Ajustarlo SOLO con validación.

    Devuelve (umbral, tabla con el coste de cada umbral).
    """
    umbrales = np.linspace(0.01, 0.99, 99) if umbrales is None else np.asarray(umbrales)
    p = np.asarray(prob_fallo)
    costes = [coste_total(y_real, binario_a_clase(p >= u, clase_alerta)) for u in umbrales]
    tabla = pd.DataFrame({"umbral": umbrales, "coste": costes})
    return float(tabla.loc[tabla["coste"].idxmin(), "umbral"]), tabla


def decision_coste_minimo(probas) -> np.ndarray:
    """Modelo de 5 clases -> la clase con menor coste esperado.

    En vez de la clase más probable, elige j que minimiza sum_i P(i) * COSTES[i, j].
    Con fallos tan caros, conviene avisar aunque el fallo no sea la clase más probable.
    """
    probas = np.asarray(probas)
    return np.argmin(probas @ COSTES, axis=1)


# ---------------------------------------------------------------- métricas

def metricas(y_real, y_pred, prob_fallo=None, nombre: str = "modelo") -> dict:
    """Todas las métricas de un modelo en una fila.

    y_real, y_pred: clases 0-4. prob_fallo (opcional): probabilidad de fallo en las
    próximas 48 time_step (clase > 0), para ROC-AUC y PR-AUC.
    Precision, recall y F1 se dan para "fallo próximo" (clase > 0 frente a 0) y en
    macro sobre las 5 clases.
    """
    y_real, y_pred = np.asarray(y_real, int), np.asarray(y_pred, int)
    fallo_real, fallo_pred = y_real > 0, y_pred > 0
    base = coste_baseline(y_real)
    coste = coste_total(y_real, y_pred)
    fila = {
        "modelo": nombre,
        "coste": coste,
        "ahorro vs no avisar (%)": round((1 - coste / base) * 100, 1) if base else np.nan,
        "precision (fallo)": precision_score(fallo_real, fallo_pred, zero_division=0),
        "recall (fallo)": recall_score(fallo_real, fallo_pred, zero_division=0),
        "F1 (fallo)": f1_score(fallo_real, fallo_pred, zero_division=0),
        "F1 macro (5 clases)": f1_score(y_real, y_pred, labels=CLASES, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_real, y_pred),
        "balanced accuracy": balanced_accuracy_score(y_real, y_pred),
        "RMSE (clases)": float(np.sqrt(np.mean((y_real - y_pred) ** 2))),
        "avisos": int(fallo_pred.sum()),
    }
    if prob_fallo is not None and fallo_real.any() and not fallo_real.all():
        fila["ROC-AUC"] = roc_auc_score(fallo_real, prob_fallo)
        fila["PR-AUC"] = average_precision_score(fallo_real, prob_fallo)
    return fila


def tabla_resultados(filas: list[dict]) -> pd.DataFrame:
    """Varias filas de metricas() en una tabla, ordenada por coste."""
    return pd.DataFrame(filas).set_index("modelo").sort_values("coste").round(3)


def fila_baseline(y_real) -> dict:
    """Fila de 'no avisar nunca', para ponerla en la tabla como referencia."""
    return metricas(y_real, np.zeros(len(y_real), int), nombre="Baseline: no avisar nunca")


# ---------------------------------------------------------------- gráficos

def grafico_confusion(y_real, y_pred, ax=None, titulo="Matriz de confusión"):
    """Matriz de confusión de 5 clases, en número de camiones."""
    ax = ax or plt.subplots(figsize=(5, 4.5))[1]
    m = confusion_matrix(y_real, y_pred, labels=CLASES)
    ConfusionMatrixDisplay(m, display_labels=[NOMBRES_CLASE[c] for c in CLASES]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set(xlabel="Predicho", ylabel="Real", title=titulo)
    ax.tick_params(axis="x", rotation=45)
    return ax


def grafico_roc(y_real, probs: dict, ax=None):
    """Curvas ROC de "fallo próximo" (clase > 0). probs: {nombre: prob_fallo}."""
    ax = ax or plt.subplots(figsize=(5, 4.5))[1]
    fallo = np.asarray(y_real) > 0
    for nombre, p in probs.items():
        fpr, tpr, _ = roc_curve(fallo, p)
        ax.plot(fpr, tpr, label=f"{nombre} (AUC = {roc_auc_score(fallo, p):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=.8, label="Azar")
    ax.set(xlabel="Falsos positivos (tasa)", ylabel="Fallos detectados (recall)", title="Curva ROC")
    ax.legend(fontsize=8)
    return ax


def grafico_umbral(tabla_umbral, base: int, umbral: float, ax=None):
    """Coste según el umbral de aviso, con el baseline y el umbral elegido."""
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    ax.plot(tabla_umbral["umbral"], tabla_umbral["coste"], label="Modelo")
    ax.axhline(base, color="grey", ls="--", label=f"No avisar nunca ({base:,})".replace(",", "."))
    ax.axvline(umbral, color="#c0392b", ls=":", label=f"Umbral elegido ({umbral:.2f})")
    ax.set(xlabel="Umbral de probabilidad para avisar", ylabel="Coste total", title="Coste según el umbral")
    ax.legend(fontsize=8)
    return ax


# ----------------------------------------------------------------- tiempos

def medir_tiempos(modelo, X_train, y_train, X_pred, repeticiones: int = 3, **fit_kwargs) -> dict:
    """Entrena el modelo y mide el tiempo de entrenamiento y de predicción.

    El de predicción es la mediana de varias repeticiones, y se da también por camión.
    Devuelve el modelo ya entrenado en la clave "modelo".
    """
    t0 = time.perf_counter()
    modelo.fit(X_train, y_train, **fit_kwargs)
    t_fit = time.perf_counter() - t0
    tiempos = []
    for _ in range(repeticiones):
        t0 = time.perf_counter()
        modelo.predict(X_pred)
        tiempos.append(time.perf_counter() - t0)
    t_pred = float(np.median(tiempos))
    return {"modelo": modelo,
            "entrenamiento (s)": round(t_fit, 2),
            "predicción (s)": round(t_pred, 4),
            "predicción por camión (ms)": round(t_pred / len(X_pred) * 1000, 4)}
