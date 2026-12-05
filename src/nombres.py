"""Nombres ilustrativos de las variables anonimizadas del SCANIA Component X Dataset.

AVISO: Scania no publica qué mide cada variable. Estos nombres son SUPUESTOS DIDÁCTICOS,
elegidos para que sean coherentes con el comportamiento observado en el EDA (03_eda):
si la variable es continua o va a saltos, su escala, sus correlaciones y qué
especificación la condiciona. NO son el significado real.

Reglas de uso:
  * Solo para mostrar (gráficos, tablas, Streamlit, formulario de BentoML).
    Los datos y los modelos usan siempre los IDs originales.
  * Mostrar siempre el ID junto al nombre: etiqueta("459") -> "Temp. refrigerante (459)".
  * Las conclusiones se escriben sobre la variable ("la 459 cambia antes del fallo"),
    nunca sobre el nombre ("la temperatura del refrigerante causa el fallo").

'confianza' indica cuánto apoyan los datos cada nombre:
  * alta: hay una razón estructural o la propia documentación de Scania lo sugiere.
  * media: encaja con el comportamiento, pero otras opciones serían igual de razonables.
  * baja: orientativo; apenas hay información para elegirlo.
"""
from __future__ import annotations

import re

AVISO = ("Nombres ilustrativos: Scania no publica el significado de las variables. "
         "Se muestran para facilitar la lectura y no son el significado real.")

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
    "167": ("Tiempo por rango de carga del motor", "Carga motor", "media",
            "Campana con el pico en el intervalo 5 de 10."),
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

# Sufijos que añade el EDA a las variables base
_SUFIJOS = {
    "_ritmo": "ritmo", "_ultimo": "último valor", "_centro_rec": "centro (uso reciente)",
    "_entropia_rec": "entropía (uso reciente)", "_centro": "centro", "_entropia": "entropía",
    "_prop": "proporción",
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
        texto += f", intervalo {intervalo}"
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
