"""Ingeniería de características del proyecto (fase 4, notebook 04_caracteristicas).

Lo usan el notebook 04, el modelado, la API de BentoML y la app de Streamlit, para que
un camión nuevo se transforme exactamente igual que los datos de entrenamiento.

Flujo para un camión nuevo (ver preparar_camiones):
    lecturas limpias (src.cleaning.Cleaner) -> crear_caracteristicas -> última lectura
    -> SeleccionEDA.transformar -> preprocesador / modelo
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler

from src import data

VENTANA = 5                     # lecturas que abarca el "uso reciente"
DT_MIN = 2.0                    # con menos time_step transcurridos el ritmo no es fiable
CONTADOR_INDICADOR = "370_0"    # casi siempre 0: solo interesa si se usa o no
CONTADOR_REDUNDANTE = "171_0"   # duplicado de 427_0 (rho = 0,96)
CONTADORES = [c for c in data.COUNTERS if c not in (CONTADOR_INDICADOR, CONTADOR_REDUNDANTE)]
SPECS_REDUNDANTES = ("Spec_0", "Spec_4")  # van con Spec_6 (V = 0,82) y Spec_2 (V = 0,86)
SPECS = [c for c in data.SPEC_COLUMNS if c not in SPECS_REDUNDANTES]
APLICACION = "Spec_7"


def columnas_histograma(h):
    return [f"{h}_{i}" for i in range(data.HISTOGRAMS[h])]


# ---------------------------------------------------------------- etiquetas

def clase_por_tiempo(restante):
    """Clase 0-4 segun el tiempo que falta para la reparacion (ventanas de Scania)."""
    r = np.round(np.asarray(restante, dtype="float64"), 2)
    return np.select([r <= 6, r <= 12, r <= 24, r <= 48], [4, 3, 2, 1], default=0)


def etiquetar_train(lecturas, tte):
    """Clase de cada lectura de train; -1 si no se puede saber.

    En un camion sin reparacion (censurado), las lecturas a 48 o menos del final son
    desconocidas: pudo fallar justo despues de acabar la observacion.
    """
    t = tte.set_index("vehicle_id")
    fin = lecturas["vehicle_id"].map(t["length_of_study_time_step"]).to_numpy(dtype="float64")
    fallo = lecturas["vehicle_id"].map(t["in_study_repair"]).to_numpy()
    clase = clase_por_tiempo(fin - lecturas["time_step"].to_numpy(dtype="float64"))
    return np.where((fallo == 0) & (clase > 0), -1, clase)


# ---------------------------------------------------------- caracteristicas

def _dividir(a, b):
    return a / b.where(b >= DT_MIN)


def _forma(h):
    """Proporciones, centro (0-1) y entropia (0-1) de un histograma, por fila."""
    n = h.shape[1]
    p = h.div(h.sum(axis=1).where(lambda s: s > 0), axis=0)
    centro = (p * np.arange(n)).sum(axis=1, min_count=1) / (n - 1)
    v = p.to_numpy()
    plogp = np.where(v > 0, v * np.log(np.where(v > 0, v, 1)), 0).sum(axis=1)
    entropia = pd.Series(-plogp / np.log(n), index=h.index).where(p.notna().any(axis=1))
    return p, centro, entropia


def crear_caracteristicas(lecturas, specs):
    """Una fila por lectura, calculada solo con esa lectura y las anteriores del camion.

    lecturas: limpias, con vehicle_id, time_step y los sensores.
    Conserva el indice original, ordenado por camion y time_step.
    """
    df = lecturas.sort_values(["vehicle_id", "time_step"])
    camion = df["vehicle_id"]
    t = df["time_step"].astype("float64")
    n_previas = df.groupby("vehicle_id").cumcount()

    def primera(x):
        return x.groupby(camion).transform("first")

    def anterior(x):
        # hace VENTANA lecturas; si aun no hay tantas, la primera del camion
        return x.groupby(camion).shift(VENTANA).where(n_previas >= VENTANA, primera(x))

    dt_hist, dt_rec = t - primera(t), t - anterior(t)
    partes = {"vehicle_id": camion, "time_step": t}

    for c in CONTADORES:
        x = df[c].astype("float64")
        # sin historial suficiente queda nulo y el preprocesador pone la mediana
        hist = _dividir(x - primera(x), dt_hist)
        rec = _dividir(x - anterior(x), dt_rec).fillna(hist)
        partes[f"{c}_ritmo"] = hist
        partes[f"{c}_ritmo_rec"] = rec
        partes[f"{c}_rel_propio"] = np.log1p(rec.clip(lower=0)) - np.log1p(hist.clip(lower=0))
    partes[f"{CONTADOR_INDICADOR}_usa"] = (df[CONTADOR_INDICADOR] > 0).astype(int)

    for h in data.HISTOGRAMS:
        x = df[columnas_histograma(h)].astype("float64")
        p, centro, entropia = _forma(x)
        _, centro_rec, entropia_rec = _forma((x - anterior(x)).clip(lower=0))
        for c in x.columns:
            partes[f"{c}_prop"] = p[c]
        partes[f"{h}_centro"] = centro
        partes[f"{h}_entropia"] = entropia
        # uso reciente frente a toda su vida; sin uso reciente no hay cambio medible
        partes[f"{h}_centro_cambio"] = (centro_rec - centro).fillna(0)
        partes[f"{h}_entropia_cambio"] = (entropia_rec - entropia).fillna(0)

    out = pd.DataFrame(partes)
    out = out.astype({c: "float32" for c in out.columns if c != "vehicle_id"})
    s = specs.set_index("vehicle_id")[SPECS].astype(str)
    return out.join(s, on="vehicle_id")


class SeleccionEDA:
    """Lo que hay que aprender de train: intervalos vacios y ritmo tipico por aplicacion."""

    def ajustar(self, f):
        # una fila por camion, para que pesen todos igual
        por_camion = f.groupby("vehicle_id").tail(1)
        props = [c for c in f.columns if c.endswith("_prop")]
        casi_cero = (por_camion[props] < 0.001).mean()
        self.vacios = casi_cero[casi_cero > 0.9].index.tolist()
        ritmos = [f"{c}_ritmo" for c in CONTADORES]
        logs = np.log1p(por_camion[ritmos].astype("float64"))
        self.medianas = logs.groupby(por_camion[APLICACION]).median().to_dict("index")
        self.mediana_global = logs.median().to_dict()
        return self

    def transformar(self, f):
        f = f.drop(columns=self.vacios)
        nuevas = {}
        for c in CONTADORES:
            r = f"{c}_ritmo"
            tipico = f[APLICACION].map({k: v[r] for k, v in self.medianas.items()})
            tipico = tipico.astype("float64").fillna(self.mediana_global[r])
            nuevas[f"{c}_rel_aplicacion"] = (np.log1p(f[r].astype("float64")) - tipico).astype("float32")
        return pd.concat([f, pd.DataFrame(nuevas, index=f.index)], axis=1)

    def guardar(self, ruta):
        Path(ruta).write_text(json.dumps(vars(self), indent=2), encoding="utf-8")

    @classmethod
    def cargar(cls, ruta):
        obj = cls()
        vars(obj).update(json.loads(Path(ruta).read_text(encoding="utf-8")))
        return obj


# ------------------------------------------------------------ preprocesador

def crear_preprocesador(columnas):
    """Normalizacion de las numericas y one-hot de las especificaciones."""
    cat = [c for c in columnas if c in SPECS]
    asim = [c for c in columnas if c.endswith(("_ritmo", "_ritmo_rec"))]
    resto = [c for c in columnas if c not in cat and c not in asim]
    return ColumnTransformer(
        [
            ("asim", Pipeline([
                ("nulos", SimpleImputer(strategy="median")),
                ("rango", StandardScaler(with_mean=False)),  # evita numeros enormes
                ("yeo_johnson", PowerTransformer()),         # corrige asimetria y normaliza
            ]), asim),
            ("resto", Pipeline([
                ("nulos", SimpleImputer(strategy="median")),
                ("escala", StandardScaler()),
            ]), resto),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ],
        verbose_feature_names_out=False,
    )


# ------------------------------------------------------------ camiones nuevos

def preparar_camiones(lecturas, specs, seleccion, columnas=None):
    """Características de la ÚLTIMA lectura de cada camión, listas para el modelo.

    lecturas y specs ya limpias (Cleaner.transform). seleccion: SeleccionEDA ajustada
    con train (models/seleccion_eda.json). columnas: orden de columnas del modelo;
    si se da, se devuelve solo eso y en ese orden.
    """
    f = crear_caracteristicas(lecturas, specs).groupby("vehicle_id").tail(1)
    f = seleccion.transformar(f).reset_index(drop=True)
    return f if columnas is None else f[["vehicle_id", *columnas]]
