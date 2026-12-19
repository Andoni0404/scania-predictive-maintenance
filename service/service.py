"""API de predicción del componente X con BentoML.

Recibe las lecturas EN BRUTO de uno o varios camiones (como en los CSV de Scania) y sus
especificaciones, y devuelve para cada camión la probabilidad de fallo en las próximas
48 time_step, el color del semáforo y la acción recomendada.

Por dentro aplica el mismo flujo que los notebooks:
    limpieza (Cleaner, 02) -> características (features.py, 04) -> última lectura
    -> selección EDA (04) -> Pipeline preprocesador + Random Forest (05) -> semáforo (06)

Arrancar en local (desde la raíz del repo):
    bentoml serve service.service:PrediccionComponenteX
Documentación interactiva (Swagger): http://localhost:3000

Endpoints (POST, JSON):
    /info           descripción del modelo, umbrales y columnas que espera
    /predecir       {"lecturas": [...], "especificaciones": [...]}  -> lista de camiones
    /predecir_csv   dos ficheros CSV (lecturas y especificaciones)  -> lista de camiones
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import bentoml
import joblib
import numpy as np
import pandas as pd
from bentoml.exceptions import InvalidArgument

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cleaning import Cleaner                      # noqa: E402
from src.data import SENSOR_COLUMNS, SPEC_COLUMNS     # noqa: E402
from src.features import SeleccionEDA, preparar_camiones  # noqa: E402

NOMBRE_MODELO = "scania_componente_x"

SEMAFORO = {
    "rojo": ("Riesgo muy alto", "Revisión urgente: llevar al taller en cuanto sea posible"),
    "naranja": ("Riesgo alto", "Programar una revisión pronto"),
    "amarillo": ("Riesgo moderado", "Revisar en la próxima visita al taller"),
    "verde": ("Riesgo bajo", "Seguir operando con normalidad"),
}


def _comprobar_columnas(df: pd.DataFrame, necesarias: list[str], nombre: str) -> None:
    faltan = [c for c in necesarias if c not in df.columns]
    if faltan:
        raise InvalidArgument(f"A '{nombre}' le faltan columnas: {faltan[:10]}{' …' if len(faltan) > 10 else ''}")


@bentoml.service(name="scania_componente_x", traffic={"timeout": 120})
class PrediccionComponenteX:
    """Predicción del riesgo de fallo del componente X en camiones Scania."""

    def __init__(self) -> None:
        ref = bentoml.models.get(f"{NOMBRE_MODELO}:latest")
        self.tag = str(ref.tag)
        self.cleaner = Cleaner.load(ref.path_of("cleaner.json"))
        self.seleccion = SeleccionEDA.cargar(ref.path_of("seleccion_eda.json"))
        final = joblib.load(ref.path_of("modelo_final.joblib"))
        self.modelo = final["modelo"]
        self.columnas = final["columnas"]
        self.umbral = final["umbral"]
        self.umbral_30 = final["umbral_30"]
        self.cortes = final["cortes_semaforo"]
        self.descripcion = final["descripcion"]

    # ------------------------------------------------------------------ lógica
    def _color(self, p: float) -> str:
        c = self.cortes
        return "rojo" if p >= c["rojo"] else "naranja" if p >= c["naranja"] else \
               "amarillo" if p >= c["amarillo"] else "verde"

    def _predecir_df(self, lecturas: pd.DataFrame, especificaciones: pd.DataFrame) -> list[dict]:
        if lecturas.empty:
            raise InvalidArgument("No hay lecturas")
        _comprobar_columnas(lecturas, ["vehicle_id", "time_step", *SENSOR_COLUMNS], "lecturas")
        _comprobar_columnas(especificaciones, ["vehicle_id", *SPEC_COLUMNS], "especificaciones")
        sin_specs = set(lecturas["vehicle_id"]) - set(especificaciones["vehicle_id"])
        if sin_specs:
            raise InvalidArgument(f"Camiones sin especificaciones: {sorted(sin_specs)[:10]}")

        t0 = time.perf_counter()
        lecturas = lecturas.copy()
        lecturas[SENSOR_COLUMNS] = lecturas[SENSOR_COLUMNS].apply(pd.to_numeric, errors="coerce")
        lecturas["time_step"] = pd.to_numeric(lecturas["time_step"], errors="coerce")
        r, s = self.cleaner.transform(lecturas, especificaciones)
        X = preparar_camiones(r, s, self.seleccion, self.columnas)
        p = self.modelo.predict_proba(X[self.columnas])[:, 1]
        ms = (time.perf_counter() - t0) * 1000

        n_lect = r.groupby("vehicle_id").size()
        ultima = r.groupby("vehicle_id")["time_step"].max()
        salida = []
        for vid, prob in zip(X["vehicle_id"], p):
            color = self._color(float(prob))
            nivel, accion = SEMAFORO[color]
            salida.append({
                "vehicle_id": int(vid) if str(vid).isdigit() else str(vid),
                "probabilidad_fallo": round(float(prob), 4),
                "semaforo": color,
                "nivel": nivel,
                "accion": accion,
                "avisar_minimo_coste": bool(prob >= self.umbral),
                "avisar_capacidad_30": bool(prob >= self.umbral_30),
                "lecturas": int(n_lect[vid]),
                "ultimo_time_step": float(ultima[vid]),
            })
        for fila in salida:
            fila["tiempo_ms_lote"] = round(ms, 1)
        return salida

    # --------------------------------------------------------------- endpoints
    @bentoml.api
    def info(self) -> dict:
        """Descripción del modelo, umbrales, cortes del semáforo y columnas de entrada."""
        return {
            "modelo": self.tag,
            "descripcion": self.descripcion,
            "objetivo": "Probabilidad de fallo del componente X en las próximas 48 time_step",
            "umbral_minimo_coste": self.umbral,
            "umbral_capacidad_30": self.umbral_30,
            "cortes_semaforo": self.cortes,
            "semaforo": {k: {"nivel": v[0], "accion": v[1]} for k, v in SEMAFORO.items()},
            "entrada": {
                "lecturas": ["vehicle_id", "time_step", *SENSOR_COLUMNS],
                "especificaciones": ["vehicle_id", *SPEC_COLUMNS],
            },
            "n_caracteristicas": len(self.columnas),
        }

    @bentoml.api
    def predecir(self, lecturas: list[dict], especificaciones: list[dict]) -> list[dict]:
        """Predice a partir de JSON: una fila por lectura y una por camión en especificaciones."""
        return self._predecir_df(pd.DataFrame(lecturas), pd.DataFrame(especificaciones))

    @bentoml.api
    def predecir_csv(self, lecturas: Path, especificaciones: Path) -> list[dict]:
        """Predice a partir de dos ficheros CSV con el formato de los CSV de Scania."""
        return self._predecir_df(pd.read_csv(lecturas), pd.read_csv(especificaciones))
