"""Funciones del análisis exploratorio (notebook 03_eda).

Trabaja sobre los datos limpios (src.cleaning.load_clean) a tres niveles:

* Camión: una fila por vehicle_id (vehicle_table). Base de casi todas las comparaciones
  entre camiones que fallan y que no.
* Lectura alineada al final de la observación (aligned_table): cada lectura con el tiempo
  que faltaba hasta la reparación (camiones que fallan) o hasta el final de la observación
  (camiones censurados, que sirven de grupo de control).
* Muestra: unos pocos camiones para dibujar series individuales.

Las mismas tablas se guardan en data/processed/eda/ para reutilizarlas en Streamlit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.data import COUNTERS, HISTOGRAMS, PROCESSED, SPEC_COLUMNS

EDA_DIR = PROCESSED / "eda"
FLAG_COLUMNS = ["flag_reinicio", "flag_salto", "n_sensores_imputados"]

# Ventanas de Scania: clase según el tiempo restante hasta el fallo (time_step)
WINDOW_EDGES = [6, 12, 24, 48]          # 4: (0, 6], 3: (6, 12], 2: (12, 24], 1: (24, 48], 0: > 48
WINDOW_NAMES = {0: "0 · > 48", 1: "1 · 48-24", 2: "2 · 24-12", 3: "3 · 12-6", 4: "4 · 6-0"}


# --------------------------------------------------------------------- utilidades

def hist_cols(h: str) -> list[str]:
    """Columnas de un histograma: '167' -> ['167_0', ..., '167_9']."""
    return [f"{h}_{i}" for i in range(HISTOGRAMS[h])]


def window_class(rul: pd.Series | np.ndarray) -> np.ndarray:
    """Clase 0-4 de Scania a partir del tiempo restante hasta el fallo."""
    rul = np.asarray(rul, dtype=float)
    cls = np.zeros(len(rul), dtype="int8")
    cls[rul <= 48] = 1
    cls[rul <= 24] = 2
    cls[rul <= 12] = 3
    cls[rul <= 6] = 4
    return cls


def wilson_interval(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Intervalo de confianza de Wilson para una proporción k/n (más fiable que el
    normal cuando n es pequeño o la proporción está cerca de 0)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return centre - half, centre + half


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Corrección de Benjamini-Hochberg para comparaciones múltiples."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    out = np.empty_like(adj)
    out[order] = adj
    return out


# ----------------------------------------------------------------- histogramas

def hist_proportions(df: pd.DataFrame) -> pd.DataFrame:
    """Pasa cada histograma de recuentos a proporciones (cada histograma suma 1).

    Devuelve columnas '<col>_prop'. Si un histograma suma 0 en una fila, queda NaN.
    """
    parts = []
    for h in HISTOGRAMS:
        cols = hist_cols(h)
        total = df[cols].sum(axis=1)
        p = df[cols].div(total.where(total > 0), axis=0)
        p.columns = [f"{c}_prop" for c in cols]
        parts.append(p)
    return pd.concat(parts, axis=1)


def hist_shape(df: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """Resume la forma de cada histograma con dos números, sin saber qué mide:

    * centro: posición media del uso entre los intervalos, de 0 (primer intervalo)
      a 1 (último). Si sube, el camión pasa más tiempo en los intervalos altos.
    * entropia: de 0 (todo el uso en un intervalo) a 1 (uso repartido por igual).
    """
    out = {}
    for h, n in HISTOGRAMS.items():
        cols = hist_cols(h)
        x = df[cols].to_numpy(dtype=float)
        total = x.sum(axis=1, keepdims=True)
        p = np.divide(x, total, out=np.full_like(x, np.nan), where=total > 0)
        out[f"{h}_centro{suffix}"] = (p * np.arange(n)).sum(axis=1) / (n - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.nansum(np.where(p > 0, p * np.log(p), 0), axis=1) / np.log(n)
        out[f"{h}_entropia{suffix}"] = np.where(total[:, 0] > 0, ent, np.nan)
    return pd.DataFrame(out, index=df.index)


def check_cumulative(readouts: pd.DataFrame) -> pd.DataFrame:
    """Comprueba con los datos SIN limpiar si contadores e histogramas son acumulados.

    Para cada variable: % de pares de lecturas consecutivas (mismo camión) en las que
    algún valor baja y % en las que el total sube. Si son acumulados, casi nunca bajan.
    """
    vid = readouts["vehicle_id"]
    same = (vid == vid.shift()).to_numpy()
    groups = {c: [c] for c in COUNTERS} | {h: hist_cols(h) for h in HISTOGRAMS}
    rows = []
    for name, cols in groups.items():
        d = readouts[cols].diff().to_numpy()[same]
        valid = ~np.isnan(d).any(axis=1)
        d = d[valid]
        rows.append({
            "variable": name,
            "tipo": "contador" if len(cols) == 1 else f"histograma ({len(cols)} intervalos)",
            "pares comparados": len(d),
            "% pares en que algún valor baja": round((d < 0).any(axis=1).mean() * 100, 3),
            "% pares en que el total sube": round((d.sum(axis=1) > 0).mean() * 100, 1),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------- tabla por camión

def vehicle_table(readouts: pd.DataFrame, specs: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Una fila por camión: estructura temporal, uso acumulado, ritmos, forma de los
    histogramas en la última lectura, indicadores de limpieza, especificaciones y etiqueta.

    En train añade 'fallo' (in_study_repair) y 'tte' (length_of_study_time_step);
    en validación y test, 'clase' (class_label).
    """
    g = readouts.groupby("vehicle_id", sort=True)
    first, last = g.first(), g.last()
    t0, t1 = first["time_step"], last["time_step"]
    span = (t1 - t0).where(t1 > t0)

    out = pd.DataFrame(index=first.index)
    out["n_lecturas"] = g.size()
    out["t_primera"] = t0
    out["t_ultima"] = t1
    out["duracion"] = t1 - t0
    out["intervalo_mediano"] = g["time_step"].diff().groupby(readouts["vehicle_id"]).median()
    out["lecturas_por_100ts"] = (out["n_lecturas"] - 1) / span * 100

    for c in COUNTERS:
        out[f"{c}_ultimo"] = last[c]
        out[f"{c}_ritmo"] = (last[c] - first[c]) / span          # incremento por time_step

    out = out.join(hist_proportions(last)).join(hist_shape(last))

    if "flag_reinicio" in readouts:
        out["lecturas_reinicio"] = g["flag_reinicio"].sum().astype(int)
        out["lecturas_salto"] = g["flag_salto"].sum().astype(int)
        out["lecturas_imputadas"] = (readouts["n_sensores_imputados"] > 0).groupby(readouts["vehicle_id"]).sum()
        out["pct_lecturas_imputadas"] = out["lecturas_imputadas"] / out["n_lecturas"] * 100

    out = out.join(specs.set_index("vehicle_id")[SPEC_COLUMNS])
    lb = labels.set_index("vehicle_id")
    if "in_study_repair" in lb:
        out["fallo"] = lb["in_study_repair"].astype(int)
        out["tte"] = lb["length_of_study_time_step"]
    else:
        out["clase"] = lb["class_label"].astype(int)
    return out.reset_index()


# ------------------------------------------------- lecturas alineadas al final

def aligned_table(readouts: pd.DataFrame, labels: pd.DataFrame, horizon: float = 150) -> pd.DataFrame:
    """Lecturas de train de los últimos `horizon` time_step de cada camión.

    'restante' = tiempo hasta la reparación (fallo = 1) o hasta el final de la
    observación (fallo = 0, grupo de control). Si una variable cambia al acercarse a 0
    solo en los camiones que fallan, es un posible precursor del fallo; si cambia igual
    en los dos grupos, es un efecto del final de la observación y no del fallo.

    Columnas por lectura:
      * <contador>_ritmo: incremento por time_step desde la lectura anterior.
      * <h>_centro / <h>_entropia: forma del histograma acumulado (toda la vida).
      * <h>_centro_rec / <h>_entropia_rec: forma del uso reciente (diferencia con la
        lectura anterior), más sensible a cambios en las últimas semanas.
    """
    lb = labels.set_index("vehicle_id")
    vid = readouts["vehicle_id"]
    end = vid.map(lb["length_of_study_time_step"])
    rul = end - readouts["time_step"]
    keep = (rul <= horizon).to_numpy()
    # incluimos también la lectura anterior a cada lectura conservada para poder calcular diferencias
    prev = pd.Series(keep).groupby(vid.to_numpy()).shift(-1, fill_value=False).to_numpy()
    sub = readouts.loc[keep | prev].copy()
    sub["restante"] = rul[keep | prev].to_numpy()

    g = sub.groupby("vehicle_id", sort=False)
    dt = g["time_step"].diff()
    out = sub[["vehicle_id", "time_step", "restante"]].copy()
    for c in COUNTERS:
        out[f"{c}_ritmo"] = g[c].diff() / dt.where(dt > 0)
    out = out.join(hist_shape(sub))
    increments = g[[c for h in HISTOGRAMS for c in hist_cols(h)]].diff().clip(lower=0)
    out = out.join(hist_shape(increments, suffix="_rec"))

    out = out[sub["restante"].le(horizon).to_numpy()]
    out["fallo"] = out["vehicle_id"].map(lb["in_study_repair"]).astype(int)
    out["clase_ventana"] = window_class(out["restante"])
    return out.reset_index(drop=True)


def profile(aligned: pd.DataFrame, col: str, bin_width: float = 6) -> pd.DataFrame:
    """Mediana y rango intercuartílico de `col` por tramos de tiempo restante y grupo."""
    a = aligned[["restante", "fallo", col]].dropna()
    a = a.assign(tramo=(a["restante"] // bin_width) * bin_width + bin_width / 2)
    return (a.groupby(["fallo", "tramo"])[col]
             .agg(mediana="median", q25=lambda x: x.quantile(0.25),
                  q75=lambda x: x.quantile(0.75), n="size")
             .reset_index())


def drift(aligned: pd.DataFrame, cols: list[str], near: float = 24, far: tuple = (72, 150)) -> pd.DataFrame:
    """Cuánto cambia cada variable entre lejos del final (`far`) y cerca (< `near`),
    en los camiones que fallan frente al grupo de control.

    Se mide con el delta de Cliff (−1 a 1) entre las lecturas cercanas y las lejanas
    de cada grupo. 'diferencia' = delta en los que fallan − delta en el control: lo que
    cambia por acercarse al fallo y no solo por acercarse al final de la observación.
    """
    rows = []
    for c in cols:
        row = {"variable": c}
        for grp, name in [(1, "fallan"), (0, "control")]:
            a = aligned[aligned["fallo"] == grp]
            x = a.loc[a["restante"] < near, c].dropna()
            y = a.loc[a["restante"].between(*far), c].dropna()
            row[f"delta_{name}"] = cliffs_delta(x, y) if len(x) > 20 and len(y) > 20 else np.nan
        row["diferencia"] = row["delta_fallan"] - row["delta_control"]
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.reindex(out["diferencia"].abs().sort_values(ascending=False).index).reset_index(drop=True)


# ------------------------------------------------------- comparación de grupos

def cliffs_delta(x, y) -> float:
    """Delta de Cliff: P(x > y) − P(x < y). De −1 a 1; |d| < 0,15 despreciable,
    < 0,33 pequeño, < 0,47 mediano, ≥ 0,47 grande (Romano et al., 2006)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    u = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic").statistic
    return 2 * u / (len(x) * len(y)) - 1


def effect_size_label(d: float) -> str:
    d = abs(d)
    return "despreciable" if d < 0.15 else "pequeño" if d < 0.33 else "mediano" if d < 0.47 else "grande"


def compare_groups(table: pd.DataFrame, cols: list[str], group: str = "fallo") -> pd.DataFrame:
    """Compara cada variable entre camiones que fallan (1) y que no (0).

    Prueba de Mann-Whitney (no supone normalidad), p-valor corregido por comparaciones
    múltiples (Benjamini-Hochberg) y delta de Cliff como tamaño del efecto: con miles de
    camiones casi todo sale "significativo", así que lo que importa es el tamaño.
    Delta > 0: valores más altos en los camiones que fallan.
    """
    rows = []
    for c in cols:
        x = table.loc[table[group] == 1, c].dropna()
        y = table.loc[table[group] == 0, c].dropna()
        if len(x) < 10 or len(y) < 10 or x.nunique() + y.nunique() < 3:
            continue
        p = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic").pvalue
        rows.append({"variable": c, "mediana_fallan": x.median(), "mediana_no_fallan": y.median(),
                     "delta_cliff": cliffs_delta(x, y), "p": p})
    out = pd.DataFrame(rows)
    out["p_ajustado"] = bh_adjust(out["p"].to_numpy())
    out["efecto"] = out["delta_cliff"].map(effect_size_label)
    return out.reindex(out["delta_cliff"].abs().sort_values(ascending=False).index).reset_index(drop=True)


# ------------------------------------------------------------- especificaciones

def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """V de Cramér (0 = independientes, 1 = una determina la otra), con corrección de sesgo."""
    ct = pd.crosstab(x, y)
    if min(ct.shape) < 2:
        return np.nan
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.to_numpy().sum()
    r, k = ct.shape
    phi2 = max(0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_, k_ = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(1e-12, min(k_ - 1, r_ - 1))))


def cramers_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    m = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            m.loc[a, b] = m.loc[b, a] = cramers_v(df[a], df[b])
    return m


def spec_failure_rates(vt: pd.DataFrame) -> pd.DataFrame:
    """Tasa de reparación por categoría de cada especificación, con IC de Wilson al 95 %."""
    base = vt["fallo"].mean()
    parts = []
    for c in SPEC_COLUMNS:
        t = vt.groupby(c, observed=True)["fallo"].agg(camiones="size", fallos="sum").reset_index()
        t = t.rename(columns={c: "categoria"}).assign(especificacion=c)
        t["tasa"] = t["fallos"] / t["camiones"]
        t["ic_inf"], t["ic_sup"] = wilson_interval(t["fallos"], t["camiones"])
        t["distinta_de_la_media"] = (t["ic_inf"] > base) | (t["ic_sup"] < base)
        parts.append(t)
    cols = ["especificacion", "categoria", "camiones", "fallos", "tasa", "ic_inf", "ic_sup", "distinta_de_la_media"]
    return pd.concat(parts, ignore_index=True)[cols]


def spec_association(vt: pd.DataFrame) -> pd.DataFrame:
    """Asociación de cada especificación con el fallo: chi-cuadrado y V de Cramér."""
    rows = []
    for c in SPEC_COLUMNS:
        ct = pd.crosstab(vt[c], vt["fallo"])
        chi2, p, *_ = stats.chi2_contingency(ct)
        rows.append({"especificacion": c, "categorias": ct.shape[0], "chi2": chi2, "p": p,
                     "v_cramer": cramers_v(vt[c], vt["fallo"])})
    return pd.DataFrame(rows).sort_values("v_cramer", ascending=False).reset_index(drop=True)
