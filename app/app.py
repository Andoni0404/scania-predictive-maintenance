"""App de Streamlit: mantenimiento predictivo del componente X (SCANIA Component X Dataset).

Arrancar desde la raíz del repo (con la API de BentoML arrancada para la página de predicción):
    streamlit run app/app.py

Páginas, en dos bloques:
    Operación (taller): Predicción y lista de revisión (API BentoML) · ¿A cuántos camiones avisar?
    Análisis: Exploración de la flota · Fallos en el tiempo · Perfiles de uso (K-Means)
              · Entrenar y comparar modelos (incluye la red neuronal del notebook 08)
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data, eda, nombres                    # noqa: E402
from src import evaluacion as ev                      # noqa: E402
from src.features import SPECS, crear_preprocesador   # noqa: E402

st.set_page_config(page_title="Componente X · Scania", page_icon="🚚", layout="wide")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

EDA = data.PROCESSED / "eda"
FIGURAS = ROOT / "reports" / "figures"
MOD = data.PROCESSED / "modelo"
COLORES = {"rojo": "#e74c3c", "naranja": "#f39c12", "amarillo": "#f1c40f", "verde": "#27ae60"}
EMOJI = {"rojo": "🔴", "naranja": "🟠", "amarillo": "🟡", "verde": "🟢"}
COLOR_FALLO = {0: "#6baed6", 1: "#e6550d"}
# Opciones de ingeniería de características de la página de modelos
ESCALADOS = ["Estándar + corrección de asimetría (proyecto)", "Solo estándar", "Sin escalar"]
ESCALADO_CORTO = dict(zip(ESCALADOS, ["escalado proyecto", "escalado estándar", "sin escalar"]))
RECIENTES = ("_ritmo_rec", "_rel_propio", "_cambio")
# Tasa de fallo próximo por color del semáforo, medida en test (notebook 06)
TASA_SEMAFORO = {"rojo": 11.3, "naranja": 4.8, "amarillo": 3.1, "verde": 1.5}
RITMOS = [f"{c}_ritmo" for c in data.COUNTERS]
FORMAS = [f"{h}_{m}" for h in data.HISTOGRAMS for m in ("centro", "entropia")]


# ------------------------------------------------------------------ datos

@st.cache_data(show_spinner="Cargando la tabla de camiones…")
def camiones(conjunto: str = "train") -> pd.DataFrame:
    return pd.read_parquet(EDA / f"{conjunto}_camiones.parquet")


@st.cache_data(show_spinner="Cargando lecturas alineadas…")
def alineado() -> pd.DataFrame:
    return pd.read_parquet(EDA / "train_alineado.parquet")


@st.cache_data(show_spinner="Cargando las características del modelo…")
def caracteristicas(conjunto: str) -> pd.DataFrame:
    return pd.read_parquet(MOD / f"{conjunto}.parquet")


@st.cache_resource(show_spinner="Cargando el modelo final…")
def modelo_final() -> dict:
    return joblib.load(ROOT / "models" / "modelo_final.joblib")


@st.cache_data(show_spinner="Calculando probabilidades del modelo final…")
def probabilidades(conjunto: str) -> tuple[np.ndarray, np.ndarray]:
    f, df = modelo_final(), caracteristicas(conjunto)
    return df["class_label"].to_numpy(), f["modelo"].predict_proba(df[f["columnas"]])[:, 1]


def pct(x: float, dec: int = 1) -> str:
    """Porcentaje en formato español: 0.096 -> '9,6 %'."""
    return f"{x * 100:.{dec}f} %".replace(".", ",")


def fig_ax(w=9, h=4):
    return plt.subplots(figsize=(w, h))


def etq(c: str) -> str:
    return nombres.etiqueta(c)


def aviso_nombres():
    st.caption("ℹ️ " + nombres.AVISO)


# ------------------------------------------------------------------ páginas

def pagina_inicio():
    st.title("🚚 Mantenimiento predictivo del componente X")
    st.markdown(
        "**¿Se puede anticipar, con los datos que registra un camión Scania, si su componente X va a "
        "necesitar una reparación en las próximas 48 unidades de tiempo, y avisar con el menor coste?**\n\n"
        "Datos: *SCANIA Component X Dataset* (Scania CV AB y Universidad de Estocolmo, CC BY 4.0). "
        "23.550 camiones en entrenamiento y unos 5.000 en validación y en test, con lecturas periódicas de "
        "8 contadores y 6 histogramas de uso, y 8 especificaciones del camión.")
    vt = camiones()
    c = st.columns(4)
    c[0].metric("Camiones (train)", f"{len(vt):,}".replace(",", "."))
    c[1].metric("Reparados en train", pct(vt["fallo"].mean()))
    c[2].metric("Ahorro en test", "31 %", help="Frente a no avisar nunca (IC 95 %: 19-40 %), notebook 06")
    c[3].metric("ROC-AUC en test", "0,70", help="IC 95 %: 0,66-0,74")
    st.subheader("Cómo se usa esta app")
    st.markdown("""
La app tiene **dos bloques**, para dos usuarios distintos:

| Bloque | Página | Qué responde |
|---|---|---|
| **Operación** (jefe de taller) | **Predicción y lista de revisión** | Sube las lecturas de la flota y obtén, con la API de BentoML, qué camiones revisar esta semana según la capacidad del taller |
| | **¿A cuántos camiones avisar?** | Cuánto se ahorra según la capacidad del taller; qué significa cada color del semáforo |
| **Análisis** (equipo de datos) | **Exploración de la flota** | Cómo son las variables, cómo se relacionan y qué configuraciones fallan más |
| | **Fallos en el tiempo** | Cuándo falla el componente y qué cambia antes del fallo |
| | **Perfiles de uso** | Qué tipos de uso hay (K-Means) y cuál falla más |
| | **Entrenar y comparar modelos** | Entrenar modelos con los parámetros que elijas y compararlos con el coste de Scania; resultado de la red neuronal de secuencias |

Lo que se desplegaría en producción es el bloque de **operación** junto con la API; el de análisis sirve para entender y mejorar el modelo.
""")
    st.subheader("Hallazgos principales")
    st.markdown("""
- **La señal está en *quién* es el camión, no en *cuándo* va a fallar:** los que fallan usan más el motor y lo tienen más tiempo caliente durante toda su vida, pero apenas cambian justo antes del fallo. Ni una **red neuronal recurrente** optimizada con Optuna encuentra esa señal: empata con el Random Forest.
- **Uso intenso = el doble de reparaciones** (10,9 % frente a 4,6 %), y el componente falla **antes**. Con motores Cat5 o Cat10 y uso intenso, la tasa llega al 23-30 %.
- **El modelo (Random Forest) ahorra un 31 % del coste** en test frente a no avisar nunca. El semáforo ordena bien: en rojo falla el 11 % de los camiones, en verde el 1,5 %.
- **Se evitaron dos atajos** que inflaban los resultados en train (`time_step` y la duración del historial).
""")
    aviso_nombres()


def pagina_exploracion():
    st.title("🔎 Exploración de la flota")
    vt = camiones()
    apps = sorted(vt["Spec_7"].astype(str).unique())
    sel_apps = st.sidebar.multiselect(f"Filtrar por {etq('Spec_7')}", apps, default=apps)
    vt = vt[vt["Spec_7"].astype(str).isin(sel_apps)]
    st.caption(f"{len(vt):,} camiones seleccionados".replace(",", ".") + f" · {pct(vt['fallo'].mean())} reparados")

    t1, t2, t3 = st.tabs(["Variables", "Correlaciones", "Especificaciones"])
    with t1:
        tipo = st.radio("Tipo de variable", ["Ritmo de un contador", "Forma de un histograma"], horizontal=True)
        opciones = RITMOS if tipo.startswith("Ritmo") else FORMAS
        var = st.selectbox("Variable", opciones, format_func=etq)
        log = tipo.startswith("Ritmo") and st.checkbox("Escala logarítmica", value=True)
        x = vt[[var, "fallo"]].dropna()
        valores = np.log10(x[var].clip(lower=0) + 1) if log else x[var]
        fig, ax = fig_ax()
        for f, nombre in [(0, "No reparados"), (1, "Reparados")]:
            ax.hist(valores[x["fallo"] == f], bins=60, alpha=.6, density=True, color=COLOR_FALLO[f], label=nombre)
        ax.set(xlabel=("log10(1 + valor) · " if log else "") + etq(var), ylabel="Densidad")
        ax.legend()
        st.pyplot(fig)
        d = eda.cliffs_delta(x.loc[x["fallo"] == 1, var].to_numpy(), x.loc[x["fallo"] == 0, var].to_numpy())
        c = st.columns(3)
        c[0].metric("Mediana (reparados)", f"{x.loc[x['fallo'] == 1, var].median():,.3g}")
        c[1].metric("Mediana (no reparados)", f"{x.loc[x['fallo'] == 0, var].median():,.3g}")
        c[2].metric("Delta de Cliff", f"{d:+.2f}", help=f"Tamaño del efecto: {eda.effect_size_label(d)}. "
                    "Positivo = mayor en los reparados.")
    with t2:
        por_defecto = RITMOS[:4] + FORMAS[:4]
        vars_c = st.multiselect("Variables", RITMOS + FORMAS, default=por_defecto, format_func=etq)
        if len(vars_c) >= 2:
            corr = vt[vars_c].corr(method="spearman")
            fig, ax = fig_ax(9, 7)
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax,
                        xticklabels=[nombres.nombre(v, True) for v in vars_c],
                        yticklabels=[nombres.nombre(v, True) for v in vars_c], annot_kws={"size": 7})
            ax.set_title("Correlación de Spearman")
            st.pyplot(fig)
    with t3:
        spec = st.selectbox("Especificación", data.SPEC_COLUMNS, index=7, format_func=etq)
        t = vt.groupby(spec, observed=True)["fallo"].agg(camiones="size", fallos="sum").reset_index()
        t = t[t["camiones"] >= 30]
        lo, hi = eda.wilson_interval(t["fallos"], t["camiones"])
        t["tasa"] = t["fallos"] / t["camiones"] * 100
        t = t.assign(lo=lo * 100, hi=hi * 100).sort_values("tasa")
        fig, ax = fig_ax(9, max(3, len(t) * .35))
        ax.barh(t[spec].astype(str), t["tasa"], xerr=[t["tasa"] - t["lo"], t["hi"] - t["tasa"]],
                color="#2c7fb8", capsize=3)
        ax.axvline(vt["fallo"].mean() * 100, color="grey", ls="--", label="Media")
        ax.set(xlabel="% de camiones reparados (IC 95 %)", title=f"Tasa de reparación por {etq(spec)}")
        ax.legend()
        st.pyplot(fig)
        st.caption("Solo categorías con al menos 30 camiones.")
    aviso_nombres()


def pagina_tiempo():
    st.title("⏱️ Fallos en el tiempo")
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test

    vt = camiones()
    t1, t2 = st.tabs(["Supervivencia", "¿Qué cambia antes del fallo?"])
    with t1:
        st.markdown("Probabilidad de que el componente siga sin fallar según el tiempo de uso (Kaplan-Meier). "
                    "Los camiones no reparados cuentan hasta el final de su observación (censurados).")
        grupo = st.selectbox("Separar por", ["Nada", "Ritmo de uso (terciles)", *data.SPEC_COLUMNS],
                             format_func=lambda g: etq(g) if g.startswith("Spec") else g)
        d = vt[["tte", "fallo"]].copy()
        if grupo == "Ritmo de uso (terciles)":
            var = st.selectbox("Contador", RITMOS, index=2, format_func=etq)
            d["grupo"] = pd.qcut(vt[var].rank(method="first"), 3, labels=["Bajo", "Medio", "Alto"])
        elif grupo.startswith("Spec"):
            top = vt[grupo].astype(str).value_counts().head(5).index
            d["grupo"] = vt[grupo].astype(str).where(vt[grupo].astype(str).isin(top))
        else:
            d["grupo"] = "Toda la flota"
        d = d.dropna()
        fig, ax = fig_ax(10, 4.5)
        for g, sub in d.groupby("grupo", observed=True):
            KaplanMeierFitter().fit(sub["tte"], sub["fallo"], label=f"{g} (n={len(sub)})").plot_survival_function(ax=ax)
        ax.set(xlabel="time_step (≈ días)", ylabel="Probabilidad de seguir sin fallar")
        if d["grupo"].nunique() > 1:
            p = multivariate_logrank_test(d["tte"], d["grupo"], d["fallo"]).p_value
            ax.set_title(f"Log-rank p = {p:.1e}")
        st.pyplot(fig)
    with t2:
        st.markdown("Cada camión se alinea con el final de su observación (el fallo, si lo hay). "
                    "Si una variable cambiara antes del fallo, la línea roja se separaría de la azul al acercarse al 0.")
        al = alineado()
        cols = [c for c in al.columns if c.endswith(("_ritmo", "_centro", "_entropia", "_centro_rec", "_entropia_rec"))]
        var = st.selectbox("Variable", cols, format_func=etq)
        a = al[["restante", "fallo", var]].dropna()
        a["tramo"] = (a["restante"] // 10 * 10).clip(upper=150)
        m = a.groupby(["fallo", "tramo"])[var].median().unstack(0)
        fig, ax = fig_ax(10, 4)
        for f, nombre in [(0, "No reparados"), (1, "Reparados")]:
            if f in m:
                ax.plot(m.index, m[f], marker="o", ms=3, color=COLOR_FALLO[f], label=nombre)
        ax.invert_xaxis()
        ax.set(xlabel="time_step hasta el final de la observación", ylabel=f"Mediana · {etq(var)}")
        ax.legend()
        st.pyplot(fig)
        st.caption("Conclusión del EDA: los reparados son distintos durante todo el periodo, pero la diferencia "
                   "apenas crece al acercarse al fallo.")
    aviso_nombres()


def pagina_perfiles():
    st.title("🧩 Perfiles de uso (aprendizaje no supervisado)")
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    st.markdown("Se agrupan los camiones **solo por cómo se usan** (sin la etiqueta de fallo) con K-Means, "
                "y después se mira cuánto se repara cada grupo. Los grupos describen el **uso**, no el **motivo** del fallo.")
    vt = camiones()
    uso = [f"{c}_ritmo" for c in ["666_0", "427_0", "837_0", "309_0", "835_0", "100_0"]]
    X = pd.concat([np.log1p(vt[uso].clip(lower=0)), (vt["370_0_ritmo"] > 0).astype(float).rename("370_0_usa"),
                   vt[FORMAS]], axis=1)
    X = X.fillna(X.median())
    c1, c2 = st.columns([1, 2])
    K = c1.slider("Número de grupos (K)", 2, 6, 2)
    vars_k = c2.multiselect("Variables de uso", list(X.columns), default=list(X.columns), format_func=etq)
    if len(vars_k) < 2:
        st.warning("Elige al menos dos variables.")
        return
    Z = StandardScaler().fit_transform(X[vars_k])
    km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Z)
    lab = km.labels_
    rng = np.random.default_rng(0)
    i = rng.choice(len(Z), min(5000, len(Z)), replace=False)
    sil = silhouette_score(Z[i], lab[i])
    c = st.columns(3)
    c[0].metric("Silhouette", f"{sil:.3f}", help="De −1 a 1: más alto = grupos mejor separados. En el notebook 07, K=2 da 0,36 y el resto ≤ 0,17.")
    c[1].metric("Inercia", f"{km.inertia_:,.0f}".replace(",", "."))
    c[2].metric("Grupo más pequeño", pct(np.bincount(lab).min() / len(lab)))

    pca = PCA(2, random_state=42).fit(Z)
    P = pca.transform(Z)
    pal = sns.color_palette("tab10", K)
    a, b = st.columns(2)
    fig, ax = fig_ax(6, 4.5)
    for g in range(K):
        ax.scatter(P[lab == g, 0], P[lab == g, 1], s=2, alpha=.25, color=pal[g], label=f"Perfil {g}")
    ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.0%})", ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.0%})",
           title="Camiones en el plano del PCA")
    ax.legend(markerscale=6, fontsize=8)
    a.pyplot(fig)

    t = pd.DataFrame({"perfil": lab, "fallo": vt["fallo"]}).groupby("perfil")["fallo"].agg(camiones="size", fallos="sum")
    lo, hi = eda.wilson_interval(t["fallos"], t["camiones"])
    t["tasa"] = t["fallos"] / t["camiones"] * 100
    fig, ax = fig_ax(6, 4.5)
    ax.bar(t.index.astype(str), t["tasa"], color=pal, yerr=[t["tasa"] - lo * 100, hi * 100 - t["tasa"]], capsize=4)
    ax.axhline(vt["fallo"].mean() * 100, color="grey", ls="--", label="Media")
    for g, v in t["tasa"].items():
        ax.text(g, v + .5, f"{v:.1f} %", ha="center", fontsize=9)
    ax.set(xlabel="Perfil", ylabel="% reparados (IC 95 %)", title="Tasa de reparación por perfil")
    ax.legend()
    b.pyplot(fig)

    perfil_z = pd.DataFrame(Z, columns=vars_k).groupby(lab).mean()
    fig, ax = fig_ax(10, max(4, len(vars_k) * .32))
    sns.heatmap(perfil_z.T, cmap="RdBu_r", center=0, vmin=-1.5, vmax=1.5, annot=True, fmt=".1f", ax=ax,
                yticklabels=[etq(v) for v in vars_k], annot_kws={"size": 7},
                xticklabels=[f"Perfil {g} ({(lab == g).mean():.0%})" for g in range(K)])
    ax.set_title("Cómo es cada perfil (desviaciones respecto a la media de la flota)")
    st.pyplot(fig)
    st.info("Con K = 2 salen **uso ligero y en frío** (20 %, se repara el 4,6 %) y **uso intenso con el motor "
            "caliente** (80 %, 10,9 %). Recomendación: revisión preventiva hacia los ~170 time_step con uso intenso "
            "y ~280 con uso ligero, y entre medias el semáforo del modelo.")
    aviso_nombres()


def pagina_modelos():
    st.title("🤖 Entrenar y comparar modelos")
    st.markdown("Entrena un modelo binario (*¿fallará en las próximas 48 time_step?*) con los parámetros que elijas. "
                "Se entrena con una muestra de **camiones** de train y se evalúa en **validación** con el coste de Scania; "
                "el umbral se elige para minimizar ese coste.")
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    tr, va = caracteristicas("train"), caracteristicas("validation")
    todas = [c for c in tr.columns if c not in ("vehicle_id", "class_label")]
    sin_ts = [c for c in todas if c != "time_step"]
    f = modelo_final()
    imp = pd.Series(f["modelo"].named_steps["modelo"].feature_importances_,
                    index=f["modelo"].named_steps["prepro"].get_feature_names_out())
    imp = imp.groupby(lambda c: c.split("_Cat")[0].split("_Otras")[0]).sum().sort_values(ascending=False)
    ranking = [c for c in imp.index if c in sin_ts]

    with st.form("entrenar"):
        c = st.columns(3)
        algoritmo = c[0].selectbox("Algoritmo", ["Random Forest", "XGBoost", "Regresión logística"])
        variables = c[1].selectbox("Variables", ["Todas sin time_step", "Todas con time_step (atajo)",
                                                 "Top 40", "Top 20"])
        frac = c[2].slider("Camiones de train usados (%)", 10, 100, 30, step=10,
                           help="Menos camiones = entrena más rápido")
        c = st.columns(3)
        if algoritmo == "Random Forest":
            n_est = c[0].slider("Árboles", 50, 400, 200, step=50)
            hoja = c[1].select_slider("Mínimo de filas por hoja", [1, 5, 10, 20, 50, 100], value=20)
            prof = c[2].select_slider("Profundidad máxima", [5, 10, 15, 25, "sin límite"], value="sin límite")
        elif algoritmo == "XGBoost":
            n_est = c[0].slider("Árboles", 50, 600, 300, step=50)
            prof = c[1].slider("Profundidad", 2, 10, 5)
            lr = c[2].select_slider("Tasa de aprendizaje", [0.01, 0.03, 0.05, 0.1, 0.2], value=0.05)
        else:
            C_reg = c[0].select_slider("Regularización C", [0.01, 0.1, 1.0, 10.0], value=1.0)
        st.markdown("**Ingeniería de características**")
        c = st.columns(3)
        escalado = c[0].selectbox(
            "Escalado", ESCALADOS,
            help="El del proyecto escala y corrige la asimetría de los ritmos (Yeo-Johnson). A los árboles el "
                 "escalado les da igual; a la regresión logística, no.")
        reduccion = c[1].selectbox(
            "Reducción de dimensión", ["Ninguna", "PCA 20 componentes", "PCA 10 componentes"],
            help="La PCA se aplica después de escalar y codificar las especificaciones (one-hot).")
        recientes = c[2].checkbox(
            "Variables de tendencia reciente", value=True,
            help="Ritmo de las últimas 5 lecturas, relación con el propio historial del camión y cambio en la "
                 "forma del uso: las variables de retardo y estadísticos móviles.")
        enviado = st.form_submit_button("Entrenar y evaluar", type="primary")

    with st.expander("Qué esperar de cada opción (resultados de los notebooks 04 y 05)"):
        st.markdown(
            "- **`time_step`:** es un atajo de cómo se construyó train. Sube el AUC en train y lo hunde en validación "
            "(0,60 frente a 0,70 con la logística).\n"
            "- **Escalado:** a los árboles (Random Forest, XGBoost) no les afecta, porque solo comparan umbrales. A la "
            "regresión logística sí: sin escalar converge mal y pierde AUC.\n"
            "- **PCA:** mezcla las variables en componentes. Reduce dimensión, pero se pierde la interpretación y a los "
            "árboles no les ayuda, porque ya eligen ellos las variables útiles.\n"
            "- **Selección (top 40 / top 20):** con menos variables, el coste sube poco (35.050 y 35.315 frente a "
            "33.565 con el Random Forest).\n"
            "- **Tendencia reciente:** quitarla cambia poco, coherente con la H3. La señal está en *quién* es el "
            "camión, no en lo que acaba de cambiar.")

    if enviado:
        cols = {"Todas sin time_step": sin_ts, "Todas con time_step (atajo)": todas,
                "Top 40": ranking[:40], "Top 20": ranking[:20]}[variables]
        if not recientes:
            cols = [c for c in cols if not c.endswith(RECIENTES)]
        ids = tr["vehicle_id"].drop_duplicates().sample(frac=frac / 100, random_state=0)
        sub = tr[tr["vehicle_id"].isin(ids)]
        y = (sub["class_label"] > 0).astype(int)
        if algoritmo == "Random Forest":
            clf = RandomForestClassifier(n_estimators=n_est, min_samples_leaf=hoja, max_features="sqrt",
                                         max_depth=None if prof == "sin límite" else prof, max_samples=0.3,
                                         class_weight="balanced_subsample", n_jobs=-1, random_state=42)
        elif algoritmo == "XGBoost":
            from xgboost import XGBClassifier
            clf = XGBClassifier(n_estimators=n_est, max_depth=prof, learning_rate=lr, subsample=0.8,
                                colsample_bytree=0.8, scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1),
                                eval_metric="logloss", n_jobs=-1, random_state=42)
        else:
            clf = LogisticRegression(C=C_reg, max_iter=2000, class_weight="balanced")
        if escalado == ESCALADOS[0]:
            prepro = crear_preprocesador(cols)
        else:
            num = [c for c in cols if c not in SPECS]
            pasos = [("nulos", SimpleImputer(strategy="median"))]
            if escalado == ESCALADOS[1]:
                pasos.append(("escala", StandardScaler()))
            prepro = ColumnTransformer(
                [("num", Pipeline(pasos), num),
                 ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                  [c for c in cols if c in SPECS])],
                verbose_feature_names_out=False)
        pasos = [("prepro", prepro)]
        if reduccion != "Ninguna":
            pasos.append(("pca", PCA(n_components=int(reduccion.split()[1]), random_state=42)))
        modelo = Pipeline(pasos + [("modelo", clf)])
        with st.spinner(f"Entrenando {algoritmo} con {len(sub):,} filas…".replace(",", ".")):
            t0 = time.perf_counter()
            modelo.fit(sub[cols], y)
            t_fit = time.perf_counter() - t0
        y_val = va["class_label"].to_numpy()
        p = modelo.predict_proba(va[cols])[:, 1]
        u, tabla_u = ev.umbral_optimo(y_val, p)
        pred = ev.binario_a_clase(p >= u)
        nombre = " · ".join([algoritmo, variables, ESCALADO_CORTO[escalado]]
                            + ([reduccion.replace(" componentes", "")] if reduccion != "Ninguna" else [])
                            + ([] if recientes else ["sin tendencia"]) + [f"{frac} %"])
        m = ev.metricas(y_val, pred, p, nombre=nombre)
        m.update({"umbral": u, "entrenamiento (s)": round(t_fit, 1), "variables": len(cols)})
        st.session_state.setdefault("historial", []).append(m)

        c = st.columns(3)
        c[0].metric("Coste en validación", f"{m['coste']:,}".replace(",", "."),
                    f"-{m['ahorro vs no avisar (%)']:.0f} % vs no avisar", delta_color="inverse")
        c[1].metric("ROC-AUC", f"{m['ROC-AUC']:.3f}".replace(".", ","))
        c[2].metric("Flota avisada", pct(m["avisos"] / len(y_val), 0))
        c = st.columns(3)
        c[0].metric("Precision (fallo)", pct(m["precision (fallo)"]),
                    help="De los camiones avisados, cuántos fallan de verdad en las próximas 48 time_step")
        c[1].metric("Recall (fallo)", pct(m["recall (fallo)"], 0),
                    help="De los camiones que fallan, cuántos se avisan")
        c[2].metric("F1 (fallo)", f"{m['F1 (fallo)']:.3f}".replace(".", ","),
                    help="Media armónica de precision y recall")
        st.caption(f"{len(cols)} variables · {len(sub):,} filas de train · {t_fit:.1f} s de entrenamiento".replace(",", ".")
                   + ". Precision y F1 son bajas por diseño: la matriz de Scania hace que compense avisar de más "
                     "(un aviso cuesta 7-10; un fallo sin avisar, 200-500). La métrica que manda es el coste.")
        a, b, d = st.columns(3)
        fig, ax = fig_ax(5, 4.5)
        ev.grafico_confusion(y_val, pred, ax=ax)
        a.pyplot(fig)
        fig, ax = fig_ax(5, 4.5)
        ev.grafico_roc(y_val, {"Este modelo": p, "Random Forest final": probabilidades("validation")[1]}, ax=ax)
        b.pyplot(fig)
        fig, ax = fig_ax(5, 4.5)
        ev.grafico_umbral(tabla_u, ev.coste_baseline(y_val), u, ax=ax)
        d.pyplot(fig)
        if variables.startswith("Todas con"):
            st.warning("Con `time_step` el modelo aprende un atajo de cómo se construyó train: compara su AUC con el "
                       "de la versión sin él (en el notebook 05: 0,60 frente a 0,70 en validación).")

    hist = st.session_state.get("historial", [])
    if hist:
        st.subheader("Comparación de los modelos entrenados en esta sesión")
        h = pd.DataFrame(hist).set_index("modelo")
        st.dataframe(h[["coste", "ahorro vs no avisar (%)", "ROC-AUC", "precision (fallo)", "recall (fallo)",
                        "F1 (fallo)", "avisos", "umbral", "variables", "entrenamiento (s)"]].round(3))
        fig, ax = fig_ax(9, max(2.5, len(h) * .45))
        ax.barh(h.index, h["coste"], color="#2c7fb8")
        ax.axvline(ev.coste_baseline(va["class_label"].to_numpy()), color="grey", ls="--", label="No avisar nunca")
        ax.set(xlabel="Coste en validación (menos es mejor)")
        ax.legend()
        st.pyplot(fig)
        if st.button("Borrar historial"):
            st.session_state["historial"] = []
            st.rerun()
    with st.expander("Resultados del notebook 05 (con todo train)"):
        st.dataframe(pd.DataFrame({
            "coste": [33565, 33904, 33967, 34094, 35050, 35315, 36075, 40263, 57400],
            "ROC-AUC": [0.728, 0.737, 0.720, 0.722, 0.712, 0.687, 0.701, 0.597, np.nan],
        }, index=["Random Forest (elegido)", "Random Forest ajustado", "XGBoost", "RF sin rel_propio",
                  "RF 40 variables", "RF 20 variables", "Logística sin time_step", "Logística con time_step",
                  "No avisar nunca"]))
    seccion_red_neuronal()


def seccion_red_neuronal():
    """Resultados del notebook 08 (no entrena: la red tarda ~45 min en CPU y no está en producción)."""
    st.divider()
    st.header("🧠 Red neuronal de secuencias (notebook 08)")
    st.markdown(
        "**¿Encuentra una red neuronal una señal de *cuándo* va a fallar el camión que nuestras variables no recogen?** "
        "Es la prueba más exigente de la H3. Una **red recurrente (GRU)** lee las **últimas 16 lecturas** del camión una "
        "a una (ritmo de cada contador y forma del uso entre lecturas, sin `time_step`) junto con sus especificaciones. "
        "**Optuna** ajustó sus hiperparámetros sobre un 20 % de los camiones de train, nunca sobre validación. "
        "Como control, la misma red viendo **solo la última lectura**; las dos se entrenan con 3 semillas.")
    c = st.columns(4)
    c[0].metric("AUC en validación · GRU", "0,729", "+0,001 frente al RF", delta_color="off")
    c[1].metric("AUC · red con 1 lectura", "0,712", "-0,017 frente a la GRU", delta_color="off")
    c[2].metric("Fallos inminentes detectados", "66 %", "68 % el RF", delta_color="off",
                help="Clase 4 (menos de 6 time_step), avisando al 30 % de la flota con más riesgo")
    c[3].metric("Ahorro en test · GRU", "35 %", "31 % el RF · no significativo", delta_color="off",
                help="Diferencia de coste red - RF: -2.267 (IC 95 %: -6.416 a +1.983, incluye el 0)")

    resultados = pd.DataFrame({
        "Coste (validación)": [33565, 34067, 35481, 57400],
        "AUC (validación)": ["0,728", "0,729", "0,712", "—"],
        "Fallos detectados (validación)": ["84 %", "79 %", "81 %", "0 %"],
        "Coste (test)": [38805, 36538, 38465, 56100],
        "Ahorro (test)": ["31 %", "35 %", "31 %", "—"],
        "AUC (test)": ["0,699", "0,708", "0,700", "—"],
    }, index=["Random Forest (elegido)", "Red recurrente GRU, 16 lecturas", "Red con 1 lectura (control)",
              "No avisar nunca"])
    st.dataframe(resultados)

    t1, t2 = st.tabs(["¿Detecta mejor los fallos inminentes? (H3)", "Búsqueda con Optuna"])
    for pestana, fichero, pie in [
            (t1, "08_h3_validacion.png", "Si la red viera la degradación antes del fallo, destacaría en la clase 4. "
                                         "No pasa: los tres modelos detectan casi lo mismo en cada clase."),
            (t2, "08_optuna.png", "Meseta: las 10 mejores combinaciones dan un AUC de 0,858-0,859 (en camiones de "
                                  "train reservados). Solo importan la tasa de aprendizaje y el dropout.")]:
        with pestana:
            if (FIGURAS / fichero).exists():
                st.image(str(FIGURAS / fichero))
            else:
                st.info(f"Ejecuta el notebook 08 para generar `reports/figures/{fichero}`.")
            st.caption(pie)

    st.success(
        "**Conclusión.** Con estos datos se sabe **qué camiones** tienen riesgo, pero no **cuándo** van a fallar. "
        "Dos enfoques muy distintos (Random Forest con variables hechas a mano y red recurrente sobre las lecturas) "
        "chocan con el mismo techo: el límite lo ponen los datos. La evolución reciente aporta un poco (+0,017 de "
        "AUC frente a la red de 1 lectura), pero no anticipa el fallo inminente: **H3 ❌**.\n\n"
        "**El Random Forest sigue siendo el modelo en producción:** empata en validación, que es donde se elige; la "
        "ventaja de la red en test no es significativa; y el RF es interpretable.")


def pagina_umbral():
    st.title("🚦 ¿A cuántos camiones avisar?")
    st.markdown("Con la matriz de Scania avisar de más cuesta 7-10 y no avisar un fallo 200-500, así que el "
                "mínimo coste avisa a mucha flota. Mueve la capacidad del taller y mira qué se gana y qué se pierde. "
                "Modelo final: Random Forest (notebook 05).")
    conjunto = st.radio("Conjunto", ["test", "validation"], horizontal=True,
                        format_func=lambda c: "Test" if c == "test" else "Validación")
    y, p = probabilidades(conjunto)
    f = modelo_final()
    cap = st.slider("% de la flota que el taller puede revisar", 1, 80, 30)
    u = np.quantile(p, 1 - cap / 100)
    pred = ev.binario_a_clase(p >= u)
    m = ev.metricas(y, pred, p)
    base = ev.coste_baseline(y)
    c = st.columns(4)
    c[0].metric("Coste", f"{m['coste']:,}".replace(",", "."), f"-{m['ahorro vs no avisar (%)']:.0f} % vs no avisar",
                delta_color="inverse")
    c[1].metric("Fallos detectados", pct(m["recall (fallo)"], 0), f"{((pred > 0) & (y > 0)).sum()} de {(y > 0).sum()}",
                delta_color="off")
    c[2].metric("Camiones avisados", f"{(pred > 0).sum():,}".replace(",", "."))
    c[3].metric("Avisos que aciertan", pct(m["precision (fallo)"]))

    caps = np.linspace(.01, .80, 80)
    coste_c = [ev.coste_total(y, ev.binario_a_clase(p >= np.quantile(p, 1 - k))) for k in caps]
    rec_c = [((p >= np.quantile(p, 1 - k)) & (y > 0)).sum() / (y > 0).sum() * 100 for k in caps]
    fig, ax = fig_ax(10, 4.2)
    ax.plot(caps * 100, coste_c, lw=2, color="#2c7fb8", label="Coste")
    ax.axhline(base, color="grey", ls="--", lw=1, label="No avisar nunca")
    ax.axvline(cap, color="#c0392b", ls=":", label=f"Tu elección ({cap} %)")
    ax.axvline((p >= f["umbral"]).mean() * 100, color="black", ls=":", lw=.8, label="Mínimo coste (validación)")
    ax2 = ax.twinx()
    ax2.plot(caps * 100, rec_c, lw=2, color="#e6550d", label="Fallos detectados")
    ax2.set(ylim=(0, 100), ylabel="% fallos detectados")
    ax2.spines["right"].set_visible(True)
    ax.set(xlabel="% de la flota avisada", ylabel="Coste de Scania")
    l = ax.get_lines() + ax2.get_lines()
    ax.legend(l, [x.get_label() for x in l], fontsize=8, loc="upper right")
    st.pyplot(fig)

    st.subheader("Semáforo")
    cortes = f["cortes_semaforo"]
    color = np.select([p >= cortes["rojo"], p >= cortes["naranja"], p >= cortes["amarillo"]],
                      ["rojo", "naranja", "amarillo"], "verde")
    t = pd.DataFrame({"color": color, "fallo": y > 0}).groupby("color")["fallo"].agg(camiones="size", fallos="sum")
    t = t.reindex(list(COLORES))
    t["tasa (%)"] = (t["fallos"] / t["camiones"] * 100).round(1)
    t["% flota"] = (t["camiones"] / len(y) * 100).round(1)
    a, b = st.columns([1.3, 1])
    fig, ax = fig_ax(6, 3.5)
    ax.bar([k.capitalize() for k in t.index], t["tasa (%)"], color=list(COLORES.values()))
    ax.axhline((y > 0).mean() * 100, color="grey", ls="--", label="Media")
    ax.set(ylabel="% con fallo próximo", title="Tasa de fallo por color")
    ax.legend()
    a.pyplot(fig)
    b.dataframe(t)
    b.caption(f"Cortes fijados en validación: rojo ≥ {cortes['rojo']:.2f} · naranja ≥ {cortes['naranja']:.2f} · "
              f"amarillo ≥ {cortes['amarillo']:.2f}")


def pagina_prediccion():
    st.title("🔮 Predicción y lista de revisión")
    url = st.sidebar.text_input("URL de la API", "http://localhost:3000")
    try:
        info = requests.post(f"{url}/info", json={}, timeout=5).json()
        st.success(f"API conectada · {info['modelo']} · {info['descripcion']}")
    except Exception:
        st.error("No se puede conectar con la API. Arráncala en otra terminal con:\n\n"
                 "`bentoml serve service.service:PrediccionComponenteX`")
        return

    st.markdown("Sube las **lecturas en bruto** de uno o varios camiones y sus **especificaciones**, con el mismo "
                "formato que los CSV de Scania. La API las limpia, calcula las características y aplica el modelo.")
    origen = st.radio("Datos", ["Camiones de ejemplo (test)", "Subir mis CSV"], horizontal=True)
    ej = ROOT / "service" / "ejemplos"
    if origen.startswith("Camiones"):
        f_lect, f_esp = ej / "camiones_ejemplo_lecturas.csv", ej / "camiones_ejemplo_especificaciones.csv"
        if not f_lect.exists():
            st.warning("No hay ejemplos: genera los CSV con `python -m service.probar_api`.")
            return
        lect_bytes, esp_bytes = f_lect.read_bytes(), f_esp.read_bytes()
        st.caption(f"{pd.read_csv(io.BytesIO(esp_bytes)).shape[0]} camiones de test de `service/ejemplos/`")
    else:
        c = st.columns(2)
        up_l = c[0].file_uploader("Lecturas (CSV)", type="csv")
        up_e = c[1].file_uploader("Especificaciones (CSV)", type="csv")
        if not (up_l and up_e):
            st.info("Sube los dos ficheros. Columnas: `vehicle_id`, `time_step` y los 105 sensores; "
                    "`vehicle_id` y `Spec_0`…`Spec_7`.")
            return
        lect_bytes, esp_bytes = up_l.getvalue(), up_e.getvalue()

    if st.button("Predecir", type="primary"):
        with st.spinner("Llamando a la API…"):
            t0 = time.perf_counter()
            r = requests.post(f"{url}/predecir_csv", timeout=300,
                              files={"lecturas": ("lecturas.csv", lect_bytes, "text/csv"),
                                     "especificaciones": ("especificaciones.csv", esp_bytes, "text/csv")})
            ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            st.error(f"Error de la API ({r.status_code}): {r.text[:500]}")
            return
        res = pd.DataFrame(r.json()).sort_values("probabilidad_fallo", ascending=False)
        st.session_state["prediccion"] = (res, ms)

    if "prediccion" in st.session_state:
        res, ms = st.session_state["prediccion"]
        st.caption(f"{len(res)} camiones puntuados por la API en {ms:.0f} ms")
        c = st.columns(4)
        for col, k in zip(c, COLORES):
            col.metric(f"{EMOJI[k]} {k.capitalize()}", int((res["semaforo"] == k).sum()))

        st.subheader("🔧 Lista de revisión")
        n_min = int(res["avisar_minimo_coste"].sum())
        n = int(st.number_input(
            "¿Cuántos camiones puede revisar el taller?", min_value=0, max_value=len(res),
            value=min(n_min, len(res)), step=1,
            help="Se revisan los de más riesgo primero. El valor inicial es el que recomienda el criterio de "
                 "mínimo coste de Scania; bájalo si el taller no llega."))
        res = res.reset_index(drop=True).assign(revisar=lambda d: d.index < n)
        rev = res[res["revisar"]]
        esperados = rev["semaforo"].map(TASA_SEMAFORO).sum() / 100
        c = st.columns(3)
        c[0].metric("Camiones a revisar", f"{n} de {len(res)}", f"{pct(n / max(len(res), 1), 0)} de la flota",
                    delta_color="off")
        c[1].metric("De ellos, en rojo o naranja", int(rev["semaforo"].isin(["rojo", "naranja"]).sum()))
        c[2].metric("Fallos esperados entre los revisados", f"≈ {esperados:.1f}".replace(".", ","),
                    help="Suma de la tasa de fallo de cada color medida en test (rojo 11,3 %, naranja 4,8 %, "
                         "amarillo 3,1 %, verde 1,5 %). Es una estimación, no una predicción por camión.")
        if n < n_min:
            st.warning(f"El mínimo coste recomienda revisar {n_min} camiones; con {n} quedan sin revisar "
                       f"{n_min - n} con riesgo suficiente para compensar la revisión.")
        vista = res.assign(semaforo=res["semaforo"].map(lambda k: f"{EMOJI[k]} {k}"),
                           revisar=res["revisar"].map({True: "✅ revisar", False: ""}))
        st.dataframe(vista[["revisar", "vehicle_id", "semaforo", "probabilidad_fallo", "nivel", "accion",
                            "avisar_minimo_coste", "lecturas", "ultimo_time_step"]],
                     hide_index=True)
        a, b = st.columns(2)
        a.download_button("Descargar lista de revisión (CSV)", rev.to_csv(index=False).encode(),
                          "lista_revision.csv", "text/csv", type="primary", disabled=rev.empty)
        b.download_button("Descargar todos los resultados (CSV)", res.to_csv(index=False).encode(),
                          "predicciones.csv", "text/csv")
        vid = st.selectbox("Ver un camión", res["vehicle_id"])
        fila = res[res["vehicle_id"] == vid].iloc[0]
        st.markdown(f"### {EMOJI[fila['semaforo']]} Camión {vid}: {fila['nivel']}")
        st.progress(float(fila["probabilidad_fallo"]), text=f"Probabilidad de fallo en las próximas 48 time_step: "
                    f"{pct(fila['probabilidad_fallo'], 0)}")
        st.markdown(f"**Acción recomendada:** {fila['accion']}  \n"
                    f"Con el criterio de mínimo coste {'**sí**' if fila['avisar_minimo_coste'] else '**no**'} "
                    f"se avisaría · {fila['lecturas']} lecturas, la última en el time_step {fila['ultimo_time_step']:.0f}")
    with st.expander("Cómo funciona por dentro"):
        st.markdown("Streamlit envía los dos CSV a `POST /predecir_csv`. El servicio de BentoML carga del *model store* "
                    "la limpieza ajustada en train, la selección de variables del EDA y el Random Forest; limpia las "
                    "lecturas, calcula las características de la última lectura de cada camión y devuelve la "
                    "probabilidad, el color del semáforo y la acción. Documentación interactiva: "
                    f"[{url}]({url})")
        st.json(info, expanded=False)


navegacion = st.navigation({
    "": [st.Page(pagina_inicio, title="Inicio", icon="🏠", default=True)],
    "Operación (taller)": [
        st.Page(pagina_prediccion, title="Predicción y lista de revisión", icon="🔮"),
        st.Page(pagina_umbral, title="¿A cuántos camiones avisar?", icon="🚦"),
    ],
    "Análisis": [
        st.Page(pagina_exploracion, title="Exploración de la flota", icon="🔎"),
        st.Page(pagina_tiempo, title="Fallos en el tiempo", icon="⏱️"),
        st.Page(pagina_perfiles, title="Perfiles de uso", icon="🧩"),
        st.Page(pagina_modelos, title="Entrenar y comparar modelos", icon="🤖"),
    ],
})
navegacion.run()
