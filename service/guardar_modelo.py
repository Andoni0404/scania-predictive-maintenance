"""Empaqueta el modelo final en el model store de BentoML.

Guarda juntos los tres artefactos que necesita la API para que un camión nuevo
se trate exactamente igual que en los notebooks:

  * models/cleaner.json         limpieza ajustada en train   (02_limpieza)
  * models/seleccion_eda.json   intervalos vacíos y ritmos por aplicación (04_caracteristicas)
  * models/modelo_final.joblib  Pipeline (preprocesador + Random Forest), columnas,
                                umbrales y cortes del semáforo (05_modelado)

Uso (desde la raíz del repo, después de ejecutar los notebooks 02, 04 y 05):
    python -m service.guardar_modelo
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import bentoml
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NOMBRE = "scania_componente_x"
ARTEFACTOS = ["cleaner.json", "seleccion_eda.json", "modelo_final.joblib"]


def main() -> None:
    faltan = [a for a in ARTEFACTOS if not (ROOT / "models" / a).exists()]
    if faltan:
        sys.exit(f"Faltan en models/: {faltan}. Ejecuta antes los notebooks 02, 04 y 05.")

    final = joblib.load(ROOT / "models" / "modelo_final.joblib")
    metadatos = {
        "descripcion": final["descripcion"],
        "n_columnas": len(final["columnas"]),
        "umbral_minimo_coste": final["umbral"],
        "umbral_capacidad_30": final["umbral_30"],
        **{f"corte_{k}": v for k, v in final["cortes_semaforo"].items()},
    }
    with bentoml.models.create(NOMBRE, metadata=metadatos,
                               labels={"proyecto": "scania-predictive-maintenance"}) as modelo:
        for a in ARTEFACTOS:
            shutil.copy(ROOT / "models" / a, modelo.path_of(a))
    print(f"Guardado en el model store de BentoML: {modelo.tag}")
    for k, v in metadatos.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
