"""Capa ilustrativa de las variables anonimizadas del SCANIA Component X Dataset.

Scania no publica qué mide cada variable, en qué rango está cada intervalo de los
histogramas ni la unidad de time_step. Este módulo les da una INTERPRETACIÓN ILUSTRATIVA
(aprobada por el profesor) para que el notebook y la app se lean mejor:

  * VARIABLES: nombre de cada contador, histograma y especificación.
  * INTERVALOS: rango con unidades de cada intervalo de los 6 histogramas.
  * TIME_STEP: equivalencia supuesta de time_step en días.
  * RIESGO: semáforo y acción recomendada para cada clase 0-4 (app y BentoML).

Todo se eligió para ser coherente con lo observado en el EDA (03_eda): si la variable
es continua o va a saltos, su escala, sus correlaciones, qué especificación la condiciona
y en qué intervalos se concentra el uso. NO es el significado real.

Reglas de uso:
  * Solo para mostrar (gráficos, tablas, Streamlit, formulario de BentoML). Los CSV
    originales no se modifican y los modelos usan siempre los IDs originales.
  * Mostrar el ID junto al nombre: etiqueta("459") -> "Temp. refrigerante (459)".
  * Las conclusiones técnicas se escriben sobre la variable ("la 459 cambia antes del
    fallo"), no sobre el nombre ilustrativo.
  * Los contadores están escalados por Scania: no se les asignan unidades absolutas;
    se muestran comparados con la flota (comparar_con_flota).

'confianza' indica cuánto apoyan los datos cada nombre:
  * alta: hay una razón estructural o la propia documentación de Scania lo sugiere.
  * media: encaja con el comportamiento, pero otras opciones serían igual de razonables.
  * baja: orientativo; apenas hay información para elegirlo.
"""
from __future__ import annotations

import re

AVISO = ("Las variables del dataset están anonimizadas por Scania. Los nombres, los rangos "
         "con unidades y la equivalencia de time_step en días son una interpretación "
         "ilustrativa, aprobada por el profesor, para facilitar la lectura; no son el "
         "significado real.")

# id -> (nombre largo, nombre corto, confianza, justificación a partir del EDA)
VARIABLES: dict[str, tuple[str, str, str, str]] = {
    # ------------------------------------------------------------- contadores
    "171_0": ("Horas de motor (acumuladas)", "Horas motor", "alta",
              "Crece de forma continua y regular; casi idéntico a 427_0 (rho = 0,96)."),
    "427_0": ("Combustible consumido (acumulado)", "Combustible", "alta",
              "Casi idéntico a 171_0 (rho = 0,96); escala enorme (~900.000 por time_step)."),
    "835_0": ("Distancia recorrida (acumulada)", "Distancia", "media",
              "Continuo y ligado a horas de motor y combustible (rho = 0,79-0,85)."),
    "100_0": ("Uso del freno de servicio (acumulado)", "Freno", "baja",
              "Continuo, ligado sobre todo a 835_0 (rho = 0,50) y poco al resto."),
    "666_0": ("Tiempo al ralentí (acumulado)", "Ralentí", "media",
              "Ligado a los contadores de eventos 837_0 y 309_0 (rho = 0,67-0,80) y a Spec_7."),
    "837_0": ("Tiempo con toma de fuerza (acumulado)", "Toma de fuerza", "alta",
              "Avanza a saltos y depende casi por completo de Spec_7 (épsilon² = 0,59)."),
    "309_0": ("Activaciones de la toma de fuerza", "Activ. toma fuerza", "alta",
              "Avanza a saltos; muy ligado a 837_0 (rho = 0,90) y a Spec_7 (épsilon² = 0,55)."),
    "370_0": ("Uso del calefactor auxiliar (acumulado)", "Calefactor aux.", "baja",
              "Vale 0 en más de la mitad de los camiones (equipo que solo llevan algunos)."),
    # ------------------------------------------------------------ histogramas
    "167": ("Tiempo por rango de temperatura del aceite del motor", "Temp. aceite", "media",
            "57 % en un intervalo (temperatura regulada) y cola hacia abajo (calentamiento); se mueve "
            "con el refrigerante 459 en PC1. No puede ser la carga: 397 indica ~67 % del tiempo "
            "por debajo del 30 % de carga."),
    "272": ("Distancia por rango de temperatura ambiente", "Temp. ambiente", "alta",
            "Ejemplo de la documentación de Scania; intervalos extremos (calor) vacíos."),
    "291": ("Tiempo por rango de velocidad", "Velocidad", "media",
            "Uso repartido y un intervalo 0 grande (18 %): parado o maniobrando."),
    "158": ("Tiempo por rango de régimen del motor (rpm)", "Régimen motor", "media",
            "Concentrado en los intervalos 1-2 con una cola decreciente."),
    "459": ("Tiempo por rango de temperatura del refrigerante", "Temp. refrigerante", "alta",
            "Casi todo en los intervalos altos (temperatura de trabajo) y algo en el 0 (arranque en frío)."),
    "397": ("Tiempo por combinación carga × régimen (6 × 6)", "Carga × régimen", "alta",
            "36 intervalos = tabla 6 × 6 de dos magnitudes, con picos dispersos."),
    # ------------------------------------------------------- especificaciones
    "Spec_0": ("Configuración de ejes", "Ejes", "baja", "Muy ligada a Spec_6 (V de Cramér = 0,82)."),
    "Spec_1": ("Gama / modelo", "Gama", "baja", "La especificación con más categorías (~20)."),
    "Spec_2": ("Tipo de motor", "Motor", "baja", "Muy ligada a Spec_4 (V de Cramér = 0,86)."),
    "Spec_3": ("Tipo de cabina", "Cabina", "baja", "Pocas categorías (4)."),
    "Spec_4": ("Norma de emisiones", "Emisiones", "baja", "Casi constante (97 % en una categoría)."),
    "Spec_5": ("Transmisión", "Transmisión", "baja", "Pocas categorías (5)."),
    "Spec_6": ("Tipo de suspensión", "Suspensión", "baja", "Va con la configuración de ejes (Spec_0)."),
    "Spec_7": ("Aplicación / carrocería", "Aplicación", "alta",
               "Es la que más condiciona el uso de la toma de fuerza (837_0, 309_0)."),
}

# --------------------------------------------------------------------------------------
# Rangos ilustrativos de cada intervalo (de menor a mayor), elegidos para encajar con la
# forma media observada en el EDA (A6):
#   167 temp. aceite: pico en el intervalo 5 -> 90-100 °C (temperatura de trabajo);
#       intervalos bajos = calentamiento; > 110 °C muy poco y > 130 °C vacío.
#   272 temp. ambiente: 64 % en el intervalo 4 -> 10-20 °C; 6-9 vacíos -> calor extremo.
#   291 velocidad: intervalo 0 = 18 % -> parado; el resto, tramos de ciudad a autovía.
#   158 régimen: 63 % en los intervalos 1-2 -> 600-1.200 rpm (ralentí y crucero diésel).
#   459 refrigerante: pico en 14-15 -> 85-95 °C (temperatura de trabajo); 17-19 vacíos
#       -> sobrecalentamiento; intervalo 0 -> arranque en frío.
#   397 carga × régimen: tabla 6 × 6 (fila = carga, columna = régimen); picos en las
#       primeras columnas de cada fila -> regímenes bajos.
# --------------------------------------------------------------------------------------
_CARGA_397 = ["0-15 %", "15-30 %", "30-45 %", "45-60 %", "60-80 %", "80-100 %"]
_RPM_397 = ["< 800 rpm", "800-1.100 rpm", "1.100-1.400 rpm", "1.400-1.700 rpm",
            "1.700-2.000 rpm", "> 2.000 rpm"]

INTERVALOS: dict[str, list[str]] = {
    "167": ["< 40 °C", "40-60 °C", "60-70 °C", "70-80 °C", "80-90 °C",
            "90-100 °C", "100-110 °C", "110-120 °C", "120-130 °C", "> 130 °C"],
    "272": ["< -20 °C", "-20 a -10 °C", "-10 a 0 °C", "0 a 10 °C", "10 a 20 °C",
            "20 a 30 °C", "30 a 35 °C", "35 a 40 °C", "40 a 45 °C", "> 45 °C"],
    "291": ["0 km/h (parado)", "1-15 km/h", "15-30 km/h", "30-50 km/h", "50-60 km/h",
            "60-70 km/h", "70-75 km/h", "75-80 km/h", "80-85 km/h", "85-90 km/h", "> 90 km/h"],
    "158": ["< 600 rpm", "600-900 rpm", "900-1.200 rpm", "1.200-1.400 rpm", "1.400-1.600 rpm",
            "1.600-1.800 rpm", "1.800-2.000 rpm", "2.000-2.200 rpm", "2.200-2.400 rpm", "> 2.400 rpm"],
    "459": ["< 20 °C"] + [f"{15 + 5 * k}-{20 + 5 * k} °C" for k in range(1, 19)] + ["> 110 °C"],
    "397": [f"carga {c} · {r}" for c in _CARGA_397 for r in _RPM_397],
}

# Unidad ilustrativa de time_step (Scania no la publica). Cambiar aquí si se quiere otra.
TIME_STEP = {"unidad": "día", "unidad_plural": "días", "por_time_step": 1.0}

# Semáforo para la app: clase 0-4 de Scania -> (nivel, color, acción, ventana en time_step)
RIESGO: dict[int, tuple[str, str, str, tuple[float, float | None]]] = {
    0: ("Bajo", "🟢", "Seguir operando con normalidad", (48, None)),
    1: ("Vigilar", "🟡", "Planificar la revisión en la próxima visita al taller", (24, 48)),
    2: ("Medio", "🟠", "Programar una revisión pronto", (12, 24)),
    3: ("Alto", "🔴", "Revisión urgente", (6, 12)),
    4: ("Crítico", "🔴", "Retirar del servicio y llamar al taller", (0, 6)),
}


def a_tiempo(ts: float) -> str:
    """time_step -> texto en la unidad ilustrativa: a_tiempo(24) -> '≈ 24 días'."""
    v = ts * TIME_STEP["por_time_step"]
    unidad = TIME_STEP["unidad"] if round(v) == 1 else TIME_STEP["unidad_plural"]
    return f"≈ {v:,.0f} {unidad}".replace(",", ".")


def riesgo(clase: int) -> dict:
    """Información de la clase para mostrarla en la app."""
    nivel, color, accion, (lo, hi) = RIESGO[int(clase)]
    if hi is None:
        ventana = f"más de {lo:g} time_step ({a_tiempo(lo).replace('≈ ', '> ')})"
    else:
        ventana = f"{lo:g}-{hi:g} time_step (≈ {lo * TIME_STEP['por_time_step']:g}-" \
                  f"{hi * TIME_STEP['por_time_step']:g} {TIME_STEP['unidad_plural']})"
    return {"clase": int(clase), "nivel": nivel, "color": color, "accion": accion,
            "fallo_estimado_en": ventana}


def comparar_con_flota(valor: float, mediana_flota: float) -> str:
    """Contadores (escalados por Scania): '+30 % sobre la mediana de la flota'."""
    if not mediana_flota:
        return "sin referencia"
    d = (valor / mediana_flota - 1) * 100
    if abs(d) < 5:
        return "en la mediana de la flota"
    return f"{d:+.0f} % {'sobre' if d > 0 else 'bajo'} la mediana de la flota"


def intervalo(col: str) -> str | None:
    """Rango ilustrativo de una columna de histograma: '459_15' o '459_15_prop' -> '90-95 °C'."""
    m = re.fullmatch(r"(\d+)_(\d+)(?:_prop)?", col)
    if m and m.group(1) in INTERVALOS:
        return INTERVALOS[m.group(1)][int(m.group(2))]
    return None


# Sufijos que añade el EDA a las variables base
_SUFIJOS = {
    "_ritmo": "ritmo", "_ultimo": "último valor", "_centro_rec": "centro (uso reciente)",
    "_entropia_rec": "entropía (uso reciente)", "_centro": "centro", "_entropia": "entropía",
    "_prop": "proporción",
    # características de la fase 4 (src/features.py)
    "_ritmo_rec": "ritmo reciente", "_rel_propio": "reciente vs su historial",
    "_rel_aplicacion": "ritmo vs su aplicación", "_centro_cambio": "cambio reciente del centro",
    "_entropia_cambio": "cambio reciente de la entropía", "_usa": "lo usa (sí/no)",
}


def _base(var: str) -> tuple[str, str, str | None]:
    """Separa una columna en (id base, sufijo descriptivo, intervalo).

    '171_0_ritmo' -> ('171_0', 'ritmo', None); '167_3_prop' -> ('167', 'proporción', '3');
    '459_centro_rec' -> ('459', 'centro (uso reciente)', None).
    """
    sufijo = ""
    for s, texto in _SUFIJOS.items():
        if var.endswith(s):
            var, sufijo = var[: -len(s)], texto
            break
    if var in VARIABLES:
        return var, sufijo, None
    m = re.fullmatch(r"(\d+)_(\d+)", var)
    if m and m.group(1) in VARIABLES:           # intervalo de histograma: '167_3'
        return m.group(1), sufijo, m.group(2)
    return var, sufijo, None


def nombre(var: str, corto: bool = False) -> str:
    """Nombre ilustrativo de una variable o columna derivada. Si no lo hay, devuelve el ID."""
    base, sufijo, intervalo = _base(var)
    if base not in VARIABLES:
        return var
    texto = VARIABLES[base][1 if corto else 0]
    if intervalo is not None:
        texto += f" {INTERVALOS[base][int(intervalo)]}" if base in INTERVALOS else f", intervalo {intervalo}"
    if sufijo:
        texto += f" · {sufijo}"
    return texto


def etiqueta(var: str, corto: bool = True) -> str:
    """Nombre ilustrativo con el ID original al lado: 'Temp. refrigerante (459)'."""
    texto = nombre(var, corto=corto)
    return var if texto == var else f"{texto} ({var})"


def confianza(var: str) -> str | None:
    base, _, _ = _base(var)
    return VARIABLES[base][2] if base in VARIABLES else None


def renombrar(df, corto: bool = True):
    """Copia del DataFrame con las columnas etiquetadas. Solo para mostrar tablas."""
    return df.rename(columns=lambda c: etiqueta(str(c), corto=corto))


def tabla():
    """Tabla con todos los nombres ilustrativos, su confianza y su justificación."""
    import pandas as pd
    return pd.DataFrame(
        [(k, *v) for k, v in VARIABLES.items()],
        columns=["id", "nombre_ilustrativo", "nombre_corto", "confianza", "justificacion"],
    )


def tabla_intervalos(h: str | None = None):
    """Rangos ilustrativos de los intervalos (de un histograma o de todos)."""
    import pandas as pd
    filas = [(hh, f"{hh}_{i}", VARIABLES[hh][1], r)
             for hh, rangos in INTERVALOS.items() if h in (None, hh) for i, r in enumerate(rangos)]
    return pd.DataFrame(filas, columns=["histograma", "columna", "variable", "rango_ilustrativo"])


# Comprobación al importar: un rango por cada intervalo de cada histograma
def _check():
    from src.data import HISTOGRAMS
    for h, n in HISTOGRAMS.items():
        assert len(INTERVALOS[h]) == n, f"{h}: {len(INTERVALOS[h])} rangos para {n} intervalos"


_check()