"""Prueba la API de BentoML con camiones reales de test y comprueba la reproducibilidad.

1. Coge N camiones de test (lecturas EN BRUTO, sin limpiar) y los manda a /predecir.
2. Calcula la probabilidad de esos mismos camiones con el modelo y las características
   del notebook (data/processed/modelo/test.parquet).
3. Comprueba que coinciden: la API reproduce exactamente el flujo de los notebooks.
4. Guarda esos camiones en service/ejemplos/ como CSV, para probar la subida desde la app.

Uso (con la API arrancada en otra terminal):
    python -m service.probar_api            # 20 camiones
    python -m service.probar_api --n 50
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_split  # noqa: E402

URL = "http://localhost:3000"


def post(endpoint: str, cuerpo: dict) -> list | dict:
    req = urllib.request.Request(f"{URL}/{endpoint}", data=json.dumps(cuerpo).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="número de camiones de test")
    n = ap.parse_args().n

    print("Info del servicio:")
    info = post("info", {})
    print(f"  {info['modelo']} · {info['descripcion']} · {info['n_caracteristicas']} características")

    lecturas, specs, labels = load_split("test")
    rng = np.random.default_rng(0)
    con_fallo = labels.loc[labels["class_label"] > 0, "vehicle_id"].to_numpy()
    sin_fallo = labels.loc[labels["class_label"] == 0, "vehicle_id"].to_numpy()
    k = min(n // 2, len(con_fallo))
    ids = np.concatenate([rng.choice(con_fallo, k, replace=False), rng.choice(sin_fallo, n - k, replace=False)])
    lect = lecturas[lecturas["vehicle_id"].isin(ids)]
    esp = specs[specs["vehicle_id"].isin(ids)]

    cuerpo = {"lecturas": json.loads(lect.to_json(orient="records")),
              "especificaciones": json.loads(esp.astype({c: str for c in esp.columns if c != "vehicle_id"})
                                            .to_json(orient="records"))}
    t0 = time.perf_counter()
    resp = pd.DataFrame(post("predecir", cuerpo))
    print(f"\n/predecir: {len(resp)} camiones, {len(lect)} lecturas, {(time.perf_counter() - t0) * 1000:.0f} ms ida y vuelta")

    # Referencia: mismo modelo sobre las características del notebook 04
    final = joblib.load(ROOT / "models" / "modelo_final.joblib")
    test = pd.read_parquet(ROOT / "data" / "processed" / "modelo" / "test.parquet")
    ref = test[test["vehicle_id"].isin(ids)]
    ref = pd.DataFrame({"vehicle_id": ref["vehicle_id"],
                        "p_notebook": final["modelo"].predict_proba(ref[final["columnas"]])[:, 1],
                        "clase_real": ref["class_label"]})
    comp = resp.merge(ref, on="vehicle_id")
    dif = (comp["probabilidad_fallo"] - comp["p_notebook"]).abs().max()
    print(f"Diferencia máxima API vs notebook: {dif:.6f}  ->  {'OK, reproducible' if dif < 1e-3 else 'NO COINCIDE'}")

    cols = ["vehicle_id", "clase_real", "probabilidad_fallo", "semaforo", "accion", "lecturas"]
    print("\n" + comp.sort_values("probabilidad_fallo", ascending=False)[cols].to_string(index=False))

    ej = ROOT / "service" / "ejemplos"
    ej.mkdir(exist_ok=True)
    lect.to_csv(ej / "camiones_ejemplo_lecturas.csv", index=False)
    esp.to_csv(ej / "camiones_ejemplo_especificaciones.csv", index=False)
    print(f"\nEjemplos guardados en {ej.relative_to(ROOT)} (para probar la subida de CSV en la app)")


if __name__ == "__main__":
    main()
