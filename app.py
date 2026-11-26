"""
Dashboard: Seguridad alimentaria, producción y comercio agrícola del Perú
Tecnologías Emergentes - UNALM

Ejecutar:  streamlit run app.py
Datos:     Dataset_Masivo_Agricola_Global.csv (en la misma carpeta que este archivo)
"""
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit import runtime

# Si se ejecuta con el botón ▶ o con "python app.py", se relanza con "streamlit run"
if __name__ == "__main__" and not runtime.exists():
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__]))

# ----------------------------------------------------------------------------
# Constantes (las mismas del notebook)
# ----------------------------------------------------------------------------
CARPETA = Path(__file__).parent
LOGO = CARPETA / "logo_unalm.png"
PAIS = "PER"
ALC = "Latin America & Caribbean"

PROD = "Indice_Produccion_Alimentos"
SUB = "Prevalencia_Subalimentacion_Pct"
TIERRA = "Porcentaje_Tierra_Agricola"
EXP = "Exportaciones_Agricolas_Pct"
IMP = "Importaciones_Agricolas_Pct"
REND = "Rendimiento_Cereales_kg"

C_PERU, C_ALC, C_MUNDO = "#6d28d9", "#f59e0b", "#06b6d4"
C_ALERTA, C_GRIS, C_VERDE = "#f43f5e", "#c4b5fd", "#10b981"

REGIONES_ES = {
    "Latin America & Caribbean": "América Latina y el Caribe",
    "Sub-Saharan Africa": "África Subsahariana",
    "Europe & Central Asia": "Europa y Asia Central",
    "East Asia & Pacific": "Asia Oriental y Pacífico",
    "South Asia": "Asia del Sur",
    "Middle East, North Africa, Afghanistan & Pakistan": "Medio Oriente y Norte de África",
    "North America": "América del Norte",
}
COLORES_REGION = dict(zip(
    REGIONES_ES.values(),
    ["#6d28d9", "#f43f5e", "#06b6d4", "#f59e0b", "#ec4899", "#10b981", "#3b82f6"],
))

SECCIONES = [
    "🏠 Panorama",
    "🗂️ Datos",
    "📉 El quiebre",
    "🌍 Perú en el mundo",
    "🌎 América Latina",
    "🚢 Comercio",
    "✅ Conclusiones",
]


# ----------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Cargando y pivoteando datos...")
def cargar_datos(origen):
    """Lee el CSV tidy y lo pivotea a una fila por país-año."""
    tidy = pd.read_csv(origen)
    ancho = tidy.pivot_table(
        index=["iso3c", "Pais", "Region", "Nivel_Ingresos", "Anio"],
        columns="Indicador", values="Valor", aggfunc="mean",
    ).reset_index()
    ancho.columns.name = None
    ancho["Region_ES"] = ancho["Region"].map(REGIONES_ES).fillna(ancho["Region"])
    return ancho, len(tidy)


# ----------------------------------------------------------------------------
# Lógica
# ----------------------------------------------------------------------------
def series_comparadas(ancho, indicador):
    """Perú junto al promedio simple (no ponderado) de ALC y del mundo."""
    peru = ancho[ancho.iso3c == PAIS].set_index("Anio")[indicador].rename("Perú")
    alc = ancho[ancho.Region == ALC].groupby("Anio")[indicador].mean().rename("Promedio ALC")
    mundo = ancho.groupby("Anio")[indicador].mean().rename("Promedio mundial")
    return pd.concat([peru, alc, mundo], axis=1).sort_index()


def ajuste_lineal(pe, ini, fin):
    """Recta subalimentación ~ producción entre dos años. None si faltan datos."""
    d = pe.loc[ini:fin, [PROD, SUB]].dropna()
    if len(d) < 3 or d[PROD].nunique() < 2:
        return None
    m, q = np.polyfit(d[PROD], d[SUB], 1)
    return {"m": m, "q": q, "r": d[PROD].corr(d[SUB]), "n": len(d), "d": d}


def cambios_alc(ancho, ini, fin):
    """Cambio de producción (%) y de subalimentación (pp) por país de ALC."""
    filas = []
    for iso, g in ancho[ancho.Region == ALC].groupby("iso3c"):
        g = g.set_index("Anio")
        if ini in g.index and fin in g.index:
            dp = (g.loc[fin, PROD] / g.loc[ini, PROD] - 1) * 100
            ds = g.loc[fin, SUB] - g.loc[ini, SUB]
            if np.isfinite(dp) and np.isfinite(ds):
                filas.append((iso, g.loc[fin, "Pais"], dp, ds))
    return pd.DataFrame(filas, columns=["iso", "Pais", "dp", "ds"])


def puesto_alc(ancho, anio, indicador, ascendente):
    """Puesto del Perú en ALC y cantidad de países con dato."""
    d = (ancho[(ancho.Anio == anio) & (ancho.Region == ALC)]
         .dropna(subset=[indicador])
         .sort_values(indicador, ascending=ascendente)
         .reset_index(drop=True))
    pos = d.index[d.iso3c == PAIS]
    return (int(pos[0]) + 1 if len(pos) else None), len(d)


def valor(pe, anio, col):
    return pe[col].get(anio, np.nan)


def fmt(x, dec=1, suf=""):
    return "s/d" if pd.isna(x) else f"{x:,.{dec}f}{suf}"


# ----------------------------------------------------------------------------
# Presentación: estilos y componentes
# ----------------------------------------------------------------------------
CSS = """
<style>
.block-container {padding: 2.8rem 2rem 1.5rem; max-width: 1400px;}
h3 {font-size: 1.05rem !important; padding: .4rem 0 .2rem !important;}
[data-testid="stSidebar"] {background: linear-gradient(180deg,#1e1b4b,#4c1d95);}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label {color: #f5f3ff !important;}
[data-testid="stSidebar"] img {background: white; border-radius: 12px; padding: 6px;}
[data-testid="stSidebar"] [data-testid="stSlider"] div[data-testid*="Thumb"],
[data-testid="stSidebar"] [data-testid="stSlider"] div[data-testid*="TickBar"] {color: #fde68a !important;}
.banner {background: linear-gradient(100deg,#4338ca,#7c3aed 55%,#f43f5e); color: white;
         border-radius: 14px; padding: 8px 18px; margin-bottom: 8px;}
.banner b {font-size: 1.2rem; display: block;}
.banner span {font-size: .85rem; opacity: .92;}
.kpi {border-radius: 12px; padding: 7px 12px; color: white; margin-bottom: 4px;}
.kpi small {font-size: .74rem; opacity: .95;}
.kpi .v {font-size: 1.3rem; font-weight: 700; line-height: 1.25;}
.kpi svg {width: 100%; height: 18px; margin-top: 2px;}
.caja {background: white; border-radius: 12px; padding: 10px 14px; border-top: 5px solid;
       box-shadow: 0 2px 8px rgba(30,27,75,.08); min-height: 112px; margin-bottom: 8px;}
.caja b {display: block; margin-bottom: 2px;}
.caja div {font-size: .83rem;}
.caja em {font-size: .76rem; opacity: .7;}
</style>
"""


def mostrar(fig, alto=340, **layout):
    base = dict(template="plotly_white", height=alto, margin=dict(t=48, l=45, r=15, b=35),
                paper_bgcolor="white", plot_bgcolor="white", font=dict(size=11, color="#1e1b4b"),
                legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=""))
    base.update(layout)
    fig.update_layout(**base)
    st.plotly_chart(fig, width="stretch", theme=None)


def chispa(serie):
    """Minigráfico SVG para las tarjetas."""
    v = serie.dropna().to_numpy(dtype=float)
    if len(v) < 2:
        return ""
    rango_v = (v.max() - v.min()) or 1
    pts = " ".join(f"{i * 100 / (len(v) - 1):.1f},{24 - (x - v.min()) / rango_v * 22:.1f}"
                   for i, x in enumerate(v))
    return ('<svg viewBox="0 0 100 26" preserveAspectRatio="none"><polyline fill="none" '
            f'stroke="white" stroke-width="1.8" vector-effect="non-scaling-stroke" points="{pts}"/></svg>')


def tarjeta(col, nombre, serie, dec, suf="", unidad="", color="#6d28d9"):
    s = serie.dropna()
    if s.empty:
        texto, detalle = "s/d", "sin datos en el rango"
    else:
        texto = fmt(s.iloc[-1], dec, suf)
        detalle = f"{s.iloc[-1] - s.iloc[0]:+,.{dec}f}{unidad} desde {s.index[0]}"
        nombre = f"{nombre} · {s.index[-1]}"
    col.markdown(f'<div class="kpi" style="background:{color}"><small>{nombre}</small>'
                 f'<div class="v">{texto}</div><small>{detalle}</small>{chispa(s)}</div>',
                 unsafe_allow_html=True)


def caja(col, titulo, texto, nota, color):
    col.markdown(f'<div class="caja" style="border-color:{color}"><b>{titulo}</b>'
                 f'<div>{texto}</div><em>{nota}</em></div>', unsafe_allow_html=True)


def medidor(titulo, v, referencia, maximo, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=v, number=dict(suffix=" %", valueformat=".1f"),
        title=dict(text=titulo, font=dict(size=13)),
        gauge=dict(axis=dict(range=[0, maximo]), bar=dict(color=color),
                   threshold=dict(value=referencia, line=dict(color="#1e1b4b", width=3)))))
    mostrar(fig, 230, margin=dict(t=50, l=25, r=25, b=10))


def tabla(df, titulo="Ver datos"):
    with st.expander(f"📋 {titulo}"):
        st.dataframe(df, width="stretch")
        st.download_button("Descargar CSV", df.to_csv().encode("utf-8-sig"),
                           file_name=f"{titulo.replace(' ', '_')}.csv", mime="text/csv",
                           key=f"dl_{titulo}")


def mover(paso):
    i = SECCIONES.index(st.session_state["seccion"]) + paso
    st.session_state["seccion"] = SECCIONES[max(0, min(i, len(SECCIONES) - 1))]


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Seguridad alimentaria del Perú", page_icon="🌽", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

# Busca el CSV junto a app.py; si no está, se sube una sola vez y el aviso desaparece
encontrados = sorted(CARPETA.glob("Dataset_Masivo*.csv"))
if encontrados:
    origen = encontrados[0]
else:
    if "csv" not in st.session_state:
        st.info("Sube el archivo **Dataset_Masivo_Agricola_Global.csv** para empezar.")
        subido = st.file_uploader("Dataset", type="csv")
        if subido is None:
            st.stop()
        st.session_state["csv"] = subido.getvalue()
        st.rerun()
    origen = BytesIO(st.session_state["csv"])

ancho, n_obs = cargar_datos(origen)
pe = ancho[ancho.iso3c == PAIS].set_index("Anio").sort_index()
ANIO_MIN, ANIO_MAX = int(pe.index.min()), int(pe.index.max())

CORTE = 2014
INI_SUB = int(pe[SUB].first_valid_index())
FIN = int(pe[[PROD, SUB]].dropna().index.max())
crec_post = (valor(pe, FIN, PROD) / valor(pe, CORTE, PROD) - 1) * 100
crec_total = (valor(pe, FIN, PROD) / valor(pe, ANIO_MIN, PROD) - 1) * 100
pos_prod, n_prod = puesto_alc(ancho, FIN, PROD, False)
pos_sub, n_sub = puesto_alc(ancho, FIN, SUB, True)
comp = cambios_alc(ancho, CORTE, FIN)
n_mismo = int(((comp.dp > 0) & (comp.ds > 0)).sum())

with st.sidebar:
    if LOGO.exists():
        st.columns([1, 1, 1])[1].image(str(LOGO), width="stretch")
    st.markdown("**Seguridad alimentaria, producción y comercio agrícola del Perú**\n\n"
                "Tecnologías Emergentes · UNALM")
    st.radio("Sección", SECCIONES, key="seccion", label_visibility="collapsed")
    rango = st.slider("📅 Rango de años", ANIO_MIN, ANIO_MAX, (ANIO_MIN, ANIO_MAX))
    st.markdown("Daniel Torres Rua  \nPedro Yacila Aramburu  \nDocente: Felipe Mendiburu")

seccion = st.session_state["seccion"]

st.markdown('<div class="banner"><b>🌽 Perú: producir más no es lo mismo que alimentar mejor</b>'
            '<span>Análisis en el contexto global y regional · Fuente: Banco Mundial</span></div>',
            unsafe_allow_html=True)
en_rango = pe.loc[rango[0]:rango[1]]
k = st.columns(4)
tarjeta(k[0], "Producción de alimentos", en_rango[PROD], 1, color="#6d28d9")
tarjeta(k[1], "Subalimentación", en_rango[SUB], 1, " %", " pp", "#e11d48")
tarjeta(k[2], "Rendimiento kg/ha", en_rango[REND], 0, color="#d97706")
tarjeta(k[3], "Tierra agrícola", en_rango[TIERRA], 1, " %", " pp", "#0891b2")

# =================== PANORAMA ===================
if seccion == SECCIONES[0]:
    izq, der = st.columns([2.3, 1])
    with izq:
        a, b, v = st.columns([1, 1.3, 1])
        vista = v.radio("Vista", ["Mundo", "Sudamérica"], horizontal=True)
        opciones = {"Subalimentación (%)": (SUB, "Sunsetdark"),
                    "Producción de alimentos": (PROD, "Viridis"),
                    "Tierra agrícola (%)": (TIERRA, "Tealgrn")}
        nombre = a.selectbox("Indicador del mapa", list(opciones))
        ind, escala = opciones[nombre]
        anios = sorted(int(x) for x in ancho.dropna(subset=[ind]).Anio.unique())
        anio = b.select_slider("Año del mapa", anios, value=anios[-1])
        m = ancho[ancho.Anio == anio].dropna(subset=[ind])
        fig = px.choropleth(m, locations="iso3c", color=ind, hover_name="Pais",
                            color_continuous_scale=escala, labels={ind: nombre},
                            range_color=[m[ind].min(), m[ind].quantile(0.97)])
        fig.update_geos(showframe=False, showcoastlines=False, projection_type="natural earth",
                        landcolor="#e5e7eb")
        if vista == "Mundo":
            fig.update_geos(center=dict(lon=0, lat=10), projection_rotation=dict(lon=0),
                            lataxis_range=[-56, 80], lonaxis_range=[-170, 180])
        else:
            fig.update_geos(scope="south america", projection_type="mercator")
        # Contorno oscuro para ubicar al Perú
        fig.add_trace(go.Choropleth(locations=[PAIS], z=[0], showscale=False, hoverinfo="skip",
                                    colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
                                    marker_line=dict(color="#111827", width=3)))
        fig.update_coloraxes(colorbar=dict(orientation="h", thickness=10, len=0.65,
                                           x=0.5, xanchor="center", y=-0.02, yanchor="top", title=""))
        mostrar(fig, 340, margin=dict(t=5, l=0, r=0, b=45))
    with der:
        mediana = ancho[(ancho.Anio == FIN) & (ancho.Region == ALC)][SUB].median()
        medidor(f"Subalimentación del Perú, {FIN}", float(valor(pe, FIN, SUB)), float(mediana), 20,
                C_ALERTA)
        st.caption(f"La línea oscura es la mediana de América Latina: {mediana:.1f} %.")
        caja(st, f"🥇 Puesto {pos_prod} de {n_prod}", "en producción de alimentos en ALC",
             str(FIN), C_PERU)
        caja(st, f"⚠️ Puesto {pos_sub} de {n_sub}", "en subalimentación (1 = menos hambre)",
             str(FIN), C_ALERTA)
    st.subheader("Los 4 pilares de la seguridad alimentaria (FAO)")
    c = st.columns(4)
    caja(c[0], "🌾 Disponibilidad", "¿Hay suficientes alimentos?",
         "Se mide con: índice de producción", C_PERU)
    caja(c[1], "🛒 Acceso", "¿La gente puede conseguirlos?",
         "Se aproxima con: subalimentación", C_ALERTA)
    caja(c[2], "🥗 Utilización", "¿El cuerpo aprovecha bien lo que come? (dieta, salud, agua)",
         "Este estudio no tiene datos para medirlo", C_ALC)
    caja(c[3], "⏳ Estabilidad", "¿Se mantiene en el tiempo, aun con crisis?",
         "Este estudio no tiene datos para medirlo", C_MUNDO)

# =================== DATOS ===================
elif seccion == SECCIONES[1]:
    indicadores = [c for c in ancho.columns
                   if c not in ("iso3c", "Pais", "Region", "Nivel_Ingresos", "Anio", "Region_ES")]
    c = st.columns(3)
    c[0].metric("Observaciones", f"{n_obs:,}")
    c[1].metric("Países", ancho.iso3c.nunique())
    c[2].metric("Indicadores", len(indicadores))
    filas = []
    for col in indicadores:
        s = pe[col].dropna()
        if len(s):
            filas.append((col.replace("_", " "), int(s.index.min()), int(s.index.max()), len(s)))
    cob = pd.DataFrame(filas, columns=["Indicador", "Desde", "Hasta", "Años con dato"])
    izq, der = st.columns([1.7, 1])
    with izq:
        fig = go.Figure()
        paleta = list(COLORES_REGION.values())
        for i, f in cob.iterrows():
            fig.add_trace(go.Scatter(
                x=[f["Desde"], f["Hasta"]], y=[f["Indicador"]] * 2, mode="lines+markers",
                line=dict(color=paleta[i % len(paleta)], width=11), showlegend=False,
                hovertemplate=f"{f['Indicador']}<br>%{{x}}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        mostrar(fig, 380, title="¿Desde cuándo hay datos del Perú?")
    with der:
        reg = ancho.drop_duplicates("iso3c").Region_ES.value_counts().reset_index()
        reg.columns = ["Region_ES", "Paises"]
        fig = px.pie(reg, names="Region_ES", values="Paises", hole=0.55, color="Region_ES",
                     color_discrete_map=COLORES_REGION, title="Países por región")
        fig.update_traces(textinfo="value")
        mostrar(fig, 380, legend=dict(orientation="h", y=-0.05, x=0, title=""))
    st.caption("Flujo: CSV tidy → pivot_table (pandas) → caché de Streamlit → gráficos Plotly.")
    tabla(cob.set_index("Indicador"), "Cobertura")

# =================== QUIEBRE ===================
elif seccion == SECCIONES[2]:
    a, b = st.columns(2)
    bloques = a.multiselect("Comparar con", ["Promedio ALC", "Promedio mundial"],
                            default=["Promedio ALC", "Promedio mundial"])
    corte = b.slider("✂️ Año de corte", INI_SUB + 3, FIN - 3, CORTE)
    estilos = {"Perú": (C_PERU, 3.2, "solid"), "Promedio ALC": (C_ALC, 2, "dash"),
               "Promedio mundial": (C_MUNDO, 2, "dot")}
    izq, der = st.columns(2)
    with izq:
        fig1 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                             subplot_titles=("Producción (2014–2016 = 100)", "Subalimentación (%)"))
        for fila, ind in ((1, PROD), (2, SUB)):
            serie = series_comparadas(ancho, ind).loc[rango[0]:rango[1]]
            for nombre in ["Perú"] + bloques:
                color, grosor, trazo = estilos[nombre]
                fig1.add_trace(go.Scatter(
                    x=serie.index, y=serie[nombre], name=nombre, legendgroup=nombre,
                    showlegend=fila == 1, line=dict(color=color, width=grosor, dash=trazo),
                    hovertemplate="%{y:.1f}"), row=fila, col=1)
        if rango[0] < corte < rango[1]:
            fig1.add_vrect(x0=corte, x1=rango[1], fillcolor=C_ALERTA, opacity=0.08,
                           line_width=0, row="all", col=1)
        mostrar(fig1, 440, hovermode="x unified", margin=dict(t=70, l=40, r=10, b=30))
    with der:
        figR = go.Figure()
        resultados = []
        for ini, fin, color in ((INI_SUB, corte, C_PERU), (corte, FIN, C_ALERTA)):
            aj = ajuste_lineal(pe, ini, fin)
            if aj is None:
                continue
            d = aj["d"]
            xs = np.linspace(d[PROD].min(), d[PROD].max(), 50)
            figR.add_trace(go.Scatter(
                x=d[PROD], y=d[SUB], mode="markers", name=f"{ini}–{fin}", text=d.index.astype(str),
                marker=dict(size=10, color=color),
                hovertemplate="%{text}<br>Producción %{x:.1f}<br>Hambre %{y:.1f}%<extra></extra>"))
            figR.add_trace(go.Scatter(x=xs, y=aj["m"] * xs + aj["q"], mode="lines",
                                      showlegend=False, line=dict(color=color, width=3),
                                      hoverinfo="skip"))
            resultados.append((f"{ini}–{fin}", aj, color))
        mostrar(figR, 320, title="Relación producción vs. hambre",
                xaxis_title="Índice de producción", yaxis_title="Subalimentación (%)",
                margin=dict(t=75, l=45, r=10, b=35))
        for col, (et, aj, color) in zip(st.columns(2), resultados):
            caja(col, f"β = {aj['m']:+.3f}", f"Periodo {et}", f"r = {aj['r']:+.2f} · n = {aj['n']}", color)
    cambio = en_rango[SUB].dropna().diff().dropna()
    if len(cambio):
        fig = go.Figure(go.Bar(x=cambio.index, y=cambio,
                               marker_color=np.where(cambio > 0, C_ALERTA, C_VERDE),
                               hovertemplate="%{x}: %{y:+.2f} pp<extra></extra>"))
        mostrar(fig, 230, title="Cambio anual del hambre (rojo = subió, verde = bajó o igual)")
    tabla(en_rango[[PROD, SUB]].round(2), "Serie peruana")

# =================== MUNDO ===================
elif seccion == SECCIONES[3]:
    completos = ancho.dropna(subset=[PROD, SUB, TIERRA])
    anios = sorted(int(a) for a in completos[completos.iso3c == PAIS].Anio.unique())
    c1, c2, c3 = st.columns([2, 2, 1])
    anio = c1.select_slider("Año", anios, value=anios[-1])
    modo = c2.radio("Color por", ["Región", "Énfasis en Perú"], horizontal=True)
    animar = c3.checkbox("▶ Animar años")
    todas = sorted(completos.Region_ES.unique())
    with st.expander("Filtrar regiones"):
        regiones = st.multiselect("Regiones visibles", todas, default=todas)

    base = completos[completos.Anio == anio]
    datos = completos if animar else base
    datos = datos[datos.Region_ES.isin(regiones) | (datos.iso3c == PAIS)].sort_values("Anio").copy()
    if modo == "Región":
        color, mapa = "Region_ES", COLORES_REGION
    else:
        datos["Grupo"] = np.select([datos.iso3c == PAIS, datos.Region == ALC],
                                   ["Perú", "Resto de ALC"], "Resto del mundo")
        color, mapa = "Grupo", {"Perú": C_ALERTA, "Resto de ALC": C_ALC, "Resto del mundo": C_GRIS}
    med_x, med_y = base[PROD].median(), base[SUB].median()
    p = base[base.iso3c == PAIS].iloc[0]
    fig2 = px.scatter(
        datos, x=PROD, y=SUB, size=TIERRA, color=color, color_discrete_map=mapa,
        hover_name="Pais", size_max=38, opacity=0.7,
        animation_frame="Anio" if animar else None,
        animation_group="iso3c" if animar else None,
        range_x=[datos[PROD].min() * 0.9, datos[PROD].quantile(0.995) * 1.1],
        range_y=[0, datos[SUB].max() * 1.08],
        hover_data={"Region_ES": True, PROD: ":.1f", SUB: ":.1f", TIERRA: ":.1f"},
        labels={PROD: "Índice de producción", SUB: "Subalimentación (%)",
                TIERRA: "Tierra agrícola (%)", "Region_ES": "Región"})
    if not animar:
        fig2.add_vline(x=med_x, line=dict(color="#6b7280", width=1, dash="dash"))
        fig2.add_hline(y=med_y, line=dict(color="#6b7280", width=1, dash="dash"))
        fig2.add_annotation(x=p[PROD], y=p[SUB], text="<b>PERÚ</b>", ax=45, ay=-45,
                            arrowcolor=C_ALERTA, font=dict(color=C_ALERTA, size=13))
    mostrar(fig2, 460, margin=dict(t=70, l=45, r=10, b=35))
    st.caption(f"Tamaño de burbuja = % de tierra agrícola. Líneas = medianas de {anio}.")

    izq, der = st.columns(2)
    with izq:
        cuad = base[(base[PROD] > med_x) & (base[SUB] > med_y)]
        r = cuad.Region_ES.value_counts().reset_index()
        r.columns = ["Region_ES", "Paises"]
        fig = px.pie(r, names="Region_ES", values="Paises", hole=0.55, color="Region_ES",
                     color_discrete_map=COLORES_REGION,
                     title=f"Con el Perú: alta producción y alta hambre ({len(cuad)} países)")
        fig.update_traces(textinfo="value")
        mostrar(fig, 330, legend=dict(orientation="v", title=""))
    with der:
        d = en_rango[[TIERRA, REND]].dropna()
        if len(d) > 1:
            fig = go.Figure(go.Scatter(
                x=d[TIERRA], y=d[REND], mode="lines+markers", text=d.index.astype(str),
                line=dict(color=C_GRIS),
                marker=dict(size=9, color=d.index, colorscale="Plasma", colorbar=dict(title="Año")),
                hovertemplate="<b>%{text}</b><br>Tierra %{x:.2f}%<br>%{y:,.0f} kg/ha<extra></extra>"))
            mostrar(fig, 330, title="Más rendimiento, casi la misma tierra",
                    xaxis_title="Tierra agrícola (%)", yaxis_title="kg/ha")
    tabla(base[["Pais", "Region_ES", PROD, SUB, TIERRA]].set_index("Pais").round(2), "Países del año")

# =================== ALC ===================
elif seccion == SECCIONES[4]:
    t1, t2, t3 = st.tabs(["⚖️ Cara a cara", "🏆 Ranking", "🔥 Mapa de calor"])
    with t1:
        otros = sorted(comp[comp.iso != PAIS].Pais)
        elegido = st.selectbox("Comparar al Perú con", otros,
                               index=next((otros.index(n) for n in comp[comp.iso == "DOM"].Pais
                                           if n in otros), 0))
        r_per = comp[comp.iso == PAIS].iloc[0]
        r_otro = comp[comp.Pais == elegido].iloc[0]
        c = st.columns(2)
        for col, nombre, r, color in ((c[0], "Perú", r_per, C_PERU), (c[1], elegido, r_otro, C_VERDE)):
            caja(col, nombre, f"Producción {r.dp:+.1f} % · Subalimentación {r.ds:+.1f} pp",
                 f"{CORTE}–{FIN}", color)
        izq, der = st.columns([1.3, 1])
        with izq:
            fig = go.Figure()
            resto = comp[~comp.iso.isin([PAIS, r_otro.iso])]
            for d, nombre, color, tam in ((resto, "Otros de ALC", C_GRIS, 10),
                                          (comp[comp.iso == PAIS], "Perú", C_PERU, 18),
                                          (comp[comp.iso == r_otro.iso], elegido, C_VERDE, 18)):
                fig.add_trace(go.Scatter(
                    x=d.dp, y=d.ds, mode="markers", name=nombre, text=d.Pais,
                    marker=dict(size=tam, color=color, line=dict(color="white", width=1.5)),
                    hovertemplate="<b>%{text}</b><br>Producción %{x:+.1f}%<br>Hambre %{y:+.1f} pp<extra></extra>"))
            fig.add_hline(y=0, line=dict(color="#6b7280", width=1))
            fig.add_vline(x=0, line=dict(color="#6b7280", width=1))
            mostrar(fig, 420, xaxis_title="Cambio en producción (%)",
                    yaxis_title="Cambio en subalimentación (pp)")
        with der:
            par = ancho[ancho.iso3c.isin([PAIS, r_otro.iso]) & ancho.Anio.between(*rango)]
            for ind, titulo in ((PROD, "Producción"), (SUB, "Subalimentación (%)")):
                f = px.line(par, x="Anio", y=ind, color="iso3c", title=titulo,
                            color_discrete_map={PAIS: C_PERU, r_otro.iso: C_VERDE},
                            labels={"Anio": "", ind: "", "iso3c": ""})
                mostrar(f, 205, showlegend=False, margin=dict(t=35, l=35, r=10, b=20))
        st.caption(f"{n_mismo} de {len(comp)} países produjeron más y aun así subió el hambre. "
                   f"Correlación entre ambos cambios: {comp.dp.corr(comp.ds):+.2f}.")
        tabla(comp.set_index("Pais").round(2), "Cambios en ALC")
    with t2:
        opciones = {"Subalimentación (%)": SUB, "Producción de alimentos": PROD,
                    "Rendimiento de cereales (kg/ha)": REND, "Tierra agrícola (%)": TIERRA}
        a, b = st.columns(2)
        nombre = a.selectbox("Ordenar por", list(opciones))
        ind = opciones[nombre]
        lac = ancho[(ancho.Region == ALC)].dropna(subset=[ind])
        anios = sorted(int(x) for x in lac[lac.iso3c == PAIS].Anio.unique())
        anio = b.select_slider("Año del ranking", anios, value=anios[-1])
        d = lac[lac.Anio == anio].sort_values(ind)
        fig = go.Figure(go.Bar(x=d[ind], y=d.Pais, orientation="h",
                               marker_color=np.where(d.iso3c == PAIS, C_ALERTA, C_GRIS),
                               hovertemplate="%{y}: %{x:,.1f}<extra></extra>"))
        mostrar(fig, max(380, 18 * len(d)), title=f"{nombre}, {anio}", margin=dict(t=45, l=160, r=15, b=30))
    with t3:
        h = (ancho[(ancho.Region == ALC) & ancho.Anio.between(*rango)]
             .pivot_table(index="Pais", columns="Anio", values=SUB))
        if h.empty:
            st.info("No hay datos de subalimentación en el rango elegido.")
        else:
            fig = px.imshow(h, aspect="auto", color_continuous_scale="Turbo", zmin=0, zmax=30,
                            labels=dict(x="Año", y="", color="% hambre"))
            mostrar(fig, max(420, 18 * len(h)), margin=dict(t=15, l=160, r=15, b=30))
            st.caption("La escala de color se satura en 30 %.")

# =================== COMERCIO ===================
elif seccion == SECCIONES[5]:
    st.warning("⚠️ Estos indicadores miden **materias primas agrícolas** (algodón, caucho, madera, "
               "fibras), **no alimentos**. Arándanos, uvas y paltas no aparecen aquí.")
    bal = pe[[EXP, IMP]].dropna().copy()
    bal["Saldo"] = bal[EXP] - bal[IMP]
    b = bal.loc[rango[0]:rango[1]]
    izq, der = st.columns([1.6, 1])
    with izq:
        if b.empty:
            st.info("No hay datos de comercio en el rango elegido.")
        else:
            fig3 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4],
                                 vertical_spacing=0.12,
                                 subplot_titles=("% del comercio de mercancías", "Saldo neto (pp)"))
            for col, nombre, color in ((EXP, "Exportaciones", C_PERU), (IMP, "Importaciones", C_ALC)):
                fig3.add_trace(go.Scatter(x=b.index, y=b[col], name=nombre,
                                          line=dict(color=color, width=3),
                                          hovertemplate="%{y:.2f}%"), row=1, col=1)
            fig3.add_trace(go.Bar(x=b.index, y=b.Saldo, name="Saldo", showlegend=False,
                                  marker_color=np.where(b.Saldo >= 0, C_VERDE, C_ALERTA),
                                  hovertemplate="%{y:+.2f} pp"), row=2, col=1)
            mostrar(fig3, 460, hovermode="x unified", margin=dict(t=70, l=40, r=10, b=30))
            st.caption(f"Años en déficit dentro del rango: {int((b.Saldo < 0).sum())} de {len(b)}.")
    with der:
        anios = sorted((int(a) for a in ancho.dropna(subset=[EXP]).Anio.unique()), reverse=True)
        anio = st.selectbox("Año de comparación", anios,
                            index=anios.index(2022) if 2022 in anios else 0)
        ref = ["BEN", "LBR", "CIV", "NZL", "BRA", "USA", "PER", "ARG"]
        v = ancho[(ancho.Anio == anio) & ancho.iso3c.isin(ref)].dropna(subset=[EXP]).sort_values(EXP)
        fig = go.Figure(go.Bar(
            x=v[EXP], y=v.Pais, orientation="h", text=[f"{x:.1f}%" for x in v[EXP]],
            textposition="auto",
            marker_color=[C_ALERTA if i == PAIS else C_MUNDO for i in v.iso3c]))
        mostrar(fig, 380, title="¿Qué mide este indicador?", margin=dict(t=45, l=110, r=10, b=30))
        st.caption("Si midiera alimentos, Argentina y Brasil no estarían entre los más bajos.")
    tabla(b.round(2), "Balanza")

# =================== CONCLUSIONES ===================
else:
    c = st.columns(3)
    caja(c[0], f"📈 {crec_total:+.0f} %", "creció la producción de alimentos",
         f"{ANIO_MIN}–{FIN}", C_PERU)
    caja(c[1], f"🚜 {crec_post:+.1f} %", "creció además desde el quiebre", f"{CORTE}–{FIN}", C_ALC)
    caja(c[2], f"🍽️ {valor(pe, FIN, SUB) - valor(pe, CORTE, SUB):+.1f} pp",
         "cambió la subalimentación", f"{CORTE}–{FIN}", C_ALERTA)
    st.success(f"Desde {CORTE}, producir más dejó de ir acompañado de menos hambre. "
               "La evidencia sugiere mirar el **acceso**, además de la oferta.")
    st.subheader("Líneas de política a evaluar")
    c = st.columns(4)
    caja(c[0], "💳 Ingresos", "Transferencias focalizadas y alimentación escolar", "Acceso", C_PERU)
    caja(c[1], "🚚 Logística", "Reducir el margen entre chacra y mercado", "Precios", C_ALC)
    caja(c[2], "📊 Medición", "Medir la disponibilidad interna, no solo el volumen", "Información", C_MUNDO)
    caja(c[3], "💧 Agua", "Gestionar el riesgo hídrico y climático", "Resiliencia", C_ALERTA)
    st.subheader("Lo que los datos no responden")
    st.markdown("- La hipótesis del superciclo no está demostrada (faltan PIB, ingresos y precios).\n"
                "- El índice no separa alimentos de exportación y de consumo interno.\n"
                "- La caída del comercio primario no se puede descomponer.\n"
                "- No se miden utilización ni estabilidad.")

# ---------------- Botones de avance ----------------
i = SECCIONES.index(seccion)
izq, _, der = st.columns([1, 4, 1])
izq.button("← Anterior", on_click=mover, args=(-1,), disabled=i == 0, width="stretch")
der.button("Siguiente →", on_click=mover, args=(1,), disabled=i == len(SECCIONES) - 1,
           type="primary", width="stretch")
