# =========================================================
# DASHBOARD GEOESPACIAL EDUCATIVO - SEP OAXACA
# VERSION PROFESIONAL VISUAL
# =========================================================

import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import pydeck as pdk

from math import radians, cos, sin, asin, sqrt
from sklearn.cluster import DBSCAN

# =========================================================
# CONFIGURACION
# =========================================================

st.set_page_config(
    page_title="Inteligencia Territorial Educativa Oaxaca",
    page_icon="🏫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CSS LIMPIO Y LEGIBLE
# =========================================================

st.markdown("""
<style>

/* ===========================================
FUENTE GENERAL
=========================================== */

html, body, [class*="css"] {
    font-size: 16px;
    color: #111111 !important;
}

/* ===========================================
FONDO
=========================================== */

.main {
    background-color: #f5f7fb;
}

/* ===========================================
TITULOS
=========================================== */

h1 {
    color: #0d3b66 !important;
    font-size: 42px !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #12344d !important;
    font-weight: 700 !important;
}

/* ===========================================
TEXTOS
=========================================== */

p, label, div, span {
    color: #111111 !important;
    font-size: 16px !important;
}

/* ===========================================
SIDEBAR
=========================================== */

section[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 2px solid #e5e7eb;
    padding-top: 10px;
}

/* ===========================================
METRICAS
=========================================== */

div[data-testid="metric-container"] {
    background-color: white;
    border-radius: 18px;
    padding: 18px;
    border: 1px solid #e5e7eb;
    box-shadow: 0px 3px 10px rgba(0,0,0,0.05);
}

/* ===========================================
TABS PRINCIPALES
=========================================== */

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background-color: #ffffff;
    padding: 10px;
    border-radius: 16px;
    border: 1px solid #dbe4f0;
}

.stTabs [data-baseweb="tab"] {
    background-color: #e9eef6;
    border-radius: 12px;
    color: #12344d !important;
    padding: 14px 28px;
    font-size: 17px !important;
    font-weight: 700;
    border: 1px solid #dbe4f0;
}

.stTabs [aria-selected="true"] {
    background-color: #0d6efd !important;
    color: white !important;
    border: 1px solid #0d6efd !important;
}

/* ===========================================
BOTONES
=========================================== */

.stButton > button {
    border-radius: 12px;
    font-weight: 700;
}

/* ===========================================
TABLAS
=========================================== */

[data-testid="stDataFrame"] {
    border-radius: 16px;
    overflow: hidden;
}

/* ===========================================
DESCRIPCIONES
=========================================== */

.descripcion-mapa {
    background-color: #ffffff;
    padding: 22px;
    border-radius: 16px;
    border-left: 8px solid #0d6efd;
    margin-top: 10px;
    margin-bottom: 25px;
    font-size: 18px !important;
    line-height: 1.8;
    color: #111111 !important;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.05);
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# CARGA DE DATOS
# =========================================================

@st.cache_data(show_spinner=False)
def cargar_datos():

    with open("escuela_oaxaca.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    df = pd.DataFrame(data["records"])

    columnas = {
        1: "cct",
        2: "nombre",
        9: "municipio",
        10: "localidad",
        11: "ambito",
        15: "latitud",
        16: "longitud",
        18: "sostenimiento",
        31: "turno",
        35: "subnivel",
        36: "servicio"
    }

    df = df.rename(columns=columnas)

    df = df[list(columnas.values())].copy()

    # ==========================================
    # LIMPIEZA
    # ==========================================

    df["latitud"] = pd.to_numeric(df["latitud"], errors="coerce")
    df["longitud"] = pd.to_numeric(df["longitud"], errors="coerce")

    df = df.dropna(subset=["latitud", "longitud"])

    df = df[
        (df["latitud"] >= 15) &
        (df["latitud"] <= 19) &
        (df["longitud"] >= -99) &
        (df["longitud"] <= -93)
    ]

    columnas_texto = [
        "nombre",
        "municipio",
        "localidad",
        "ambito",
        "sostenimiento",
        "subnivel",
        "turno",
        "servicio"
    ]

    for col in columnas_texto:

        df[col] = (
            df[col]
            .astype(str)
            .str.upper()
            .str.strip()
        )

        df[col] = df[col].replace(
            ["NONE", "NULL", "NAN", ""],
            np.nan
        )

        df[col] = df[col].fillna("SIN INFORMACION")

    df = df.drop_duplicates(subset=["cct"])

    return df.reset_index(drop=True)

# =========================================================
# DISTANCIA
# =========================================================

def calcular_distancia(lat1, lon1, lat2, lon2):

    lon1, lat1, lon2, lat2 = map(
        radians,
        [lon1, lat1, lon2, lat2]
    )

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = (
        sin(dlat / 2) ** 2 +
        cos(lat1) *
        cos(lat2) *
        sin(dlon / 2) ** 2
    )

    c = 2 * asin(sqrt(a))

    return 6371 * c

# =========================================================
# PRIORIDAD
# =========================================================

def prioridad(row):

    score = 1

    if row["ambito"] == "RURAL":
        score += 3

    if row["sostenimiento"] == "PÚBLICO":
        score += 2

    if row["subnivel"] == "PRIMARIA":
        score += 2

    return score

# =========================================================
# CLUSTERS
# =========================================================

@st.cache_data(show_spinner=False)
def generar_clusters(df):

    if len(df) < 20:
        df["cluster"] = 0
        return df

    coords = df[["latitud", "longitud"]].to_numpy()

    modelo = DBSCAN(
        eps=0.08,
        min_samples=10,
        algorithm="ball_tree"
    )

    df["cluster"] = modelo.fit_predict(coords)

    return df

# =========================================================
# CARGAR DATOS
# =========================================================

df = cargar_datos()

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🎛️ FILTROS")

busqueda = st.sidebar.text_input(
    "🔎 Buscar escuela o CCT"
)

municipio = st.sidebar.selectbox(
    "🏙️ Municipio",
    ["TODOS"] + sorted(df["municipio"].unique())
)

nivel = st.sidebar.multiselect(
    "🏫 Subnivel",
    sorted(df["subnivel"].unique())
)

sostenimiento = st.sidebar.selectbox(
    "🏛️ Sostenimiento",
    ["TODOS"] + sorted(df["sostenimiento"].unique())
)

ambito = st.sidebar.selectbox(
    "🌎 Ámbito",
    ["TODOS"] + sorted(df["ambito"].unique())
)

# =========================================================
# FILTROS
# =========================================================

df_filtrado = df.copy()

if busqueda:

    df_filtrado = df_filtrado[
        (
            df_filtrado["nombre"]
            .str.contains(busqueda, case=False, na=False)
        )
        |
        (
            df_filtrado["cct"]
            .astype(str)
            .str.contains(busqueda, case=False, na=False)
        )
    ]

if municipio != "TODOS":

    df_filtrado = df_filtrado[
        df_filtrado["municipio"] == municipio
    ]

if nivel:

    df_filtrado = df_filtrado[
        df_filtrado["subnivel"].isin(nivel)
    ]

if sostenimiento != "TODOS":

    df_filtrado = df_filtrado[
        df_filtrado["sostenimiento"] == sostenimiento
    ]

if ambito != "TODOS":

    df_filtrado = df_filtrado[
        df_filtrado["ambito"] == ambito
    ]

# =========================================================
# PROXIMIDAD
# =========================================================

st.sidebar.markdown("---")

st.sidebar.subheader("📍 PROXIMIDAD")

activar_proximidad = st.sidebar.checkbox(
    "Activar análisis"
)

if activar_proximidad:

    escuela_base = st.sidebar.selectbox(
        "Escuela origen",
        sorted(df["nombre"].unique())
    )

    radio_km = st.sidebar.slider(
        "Radio KM",
        1,
        100,
        20
    )

    escuela_ref = df[
        df["nombre"] == escuela_base
    ].iloc[0]

    lat_ref = escuela_ref["latitud"]
    lon_ref = escuela_ref["longitud"]

    df_filtrado["distancia_km"] = (
        df_filtrado.apply(
            lambda row: calcular_distancia(
                lat_ref,
                lon_ref,
                row["latitud"],
                row["longitud"]
            ),
            axis=1
        )
    )

    df_filtrado = df_filtrado[
        df_filtrado["distancia_km"] <= radio_km
    ]

# =========================================================
# MAPA
# =========================================================

df_mapa = df_filtrado.copy()

df_mapa["prioridad"] = (
    df_mapa.apply(
        prioridad,
        axis=1
    )
)

df_mapa = generar_clusters(df_mapa)

df_mapa["color"] = df_mapa["prioridad"].apply(
    lambda x:
    [255, 0, 0, 220]
    if x >= 5
    else [0, 120, 255, 180]
)

# =========================================================
# TITULO
# =========================================================

st.title(
    "Atlas Educativo de Oaxaca"
)

st.markdown("""
### Análisis espacial y visualización territorial de centros educativos.
""")

# =========================================================
# KPIS
# =========================================================

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Escuelas", len(df_filtrado))
c2.metric("Municipios", df_filtrado["municipio"].nunique())
c3.metric("Clusters", df_mapa["cluster"].nunique())
c4.metric("Alta Prioridad", len(df_mapa[df_mapa["prioridad"] >= 5]))
c5.metric("Subniveles", df_filtrado["subnivel"].nunique())

# =========================================================
# VIEW
# =========================================================

view_state = pdk.ViewState(
    latitude=df_mapa["latitud"].mean(),
    longitude=df_mapa["longitud"].mean(),
    zoom=7,
    pitch=45
)

# =========================================================
# TOOLTIP MEJORADO Y LEGIBLE
# =========================================================

tooltip = {
    "html": """
    <div style="
        background-color: white;
        color: #111111;
        padding: 16px;
        border-radius: 12px;
        font-size: 16px;
        line-height: 1.7;
        min-width: 260px;
        border: 2px solid #dbe4f0;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.15);
    ">

    <div style="
        font-size:18px;
        font-weight:700;
        color:#0d3b66;
        margin-bottom:10px;
    ">
        🏫 {nombre}
    </div>

    <b>📍 Municipio:</b> {municipio}<br/>
    <b>🏘️ Localidad:</b> {localidad}<br/>
    <b>🎓 Nivel:</b> {subnivel}<br/>
    <b>🌎 Ámbito:</b> {ambito}<br/>
    <b>🧠 Cluster:</b> {cluster}

    </div>
    """,

    "style": {
        "backgroundColor": "transparent",
        "color": "#111111"
    }
}
# =========================================================
# MENUS PRINCIPALES
# =========================================================

menu = st.radio(
    "",
    [
        "🌎 Mapas",
        "📊 Analítica",
        "🧠 Inteligencia Territorial",
        "📋 Base de Datos"
    ],
    horizontal=True
)

# =========================================================
# MAPAS
# =========================================================

# =========================================================
# SELECTBOX VISUAL MEJORADO
# =========================================================

st.markdown("""
<style>

/* ===========================================
SELECTBOX STREAMLIT
=========================================== */

div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #111111 !important;
    border: 2px solid #cbd5e1 !important;
    border-radius: 14px !important;
    min-height: 55px !important;
    font-size: 18px !important;
    font-weight: 600 !important;
}

/* TEXTO DEL SELECT */
div[data-baseweb="select"] span {
    color: #111111 !important;
    font-size: 18px !important;
    font-weight: 600 !important;
}

/* MENU DESPLEGABLE */
ul {
    background-color: #ffffff !important;
}

/* OPCIONES */
li {
    background-color: #ffffff !important;
    color: #111111 !important;
    font-size: 17px !important;
}

/* HOVER OPCIONES */
li:hover {
    background-color: #dbeafe !important;
    color: #000000 !important;
}

/* LABEL */
label {
    color: #111111 !important;
    font-size: 18px !important;
    font-weight: 700 !important;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# MENU MAPAS
# =========================================================

if menu == "🌎 Mapas":

    st.subheader("🌎 Visualizaciones Territoriales")

    mapa = st.selectbox(
        "Seleccionar tipo de mapa",
        [
            "🌎 Cobertura Territorial",
            "🔥 Heatmap Educativo",
            "⬢ Mapa Hexagonal",
            "🧠 Clusters Inteligentes",
            "🏙️ Visualización 3D"
        ]
    )
    # ==========================================
    # MAPA GENERAL
    # ==========================================

    if mapa == "🌎 Cobertura Territorial":

        scatter = pdk.Layer(
            "ScatterplotLayer",
            data=df_mapa,
            get_position='[longitud, latitud]',
            get_fill_color='color',
            get_radius=2500,
            pickable=True,
            opacity=0.85
        )

        st.pydeck_chart(
            pdk.Deck(
                layers=[scatter],
                initial_view_state=view_state,
                tooltip=tooltip,
                map_style="light"
            ),
            use_container_width=True
        )

        st.markdown("""
        <div class="descripcion-mapa">
        <b>¿Qué representa este mapa?</b><br><br>

        Este mapa muestra la distribución espacial de las escuelas en Oaxaca.
        
        Permite identificar zonas con mayor cobertura educativa y regiones
        estratégicas para la planeación territorial.
        </div>
        """, unsafe_allow_html=True)

    # ==========================================
    # HEATMAP
    # ==========================================

    elif mapa == "🔥 Heatmap Educativo":

        heatmap = pdk.Layer(
            "HeatmapLayer",
            data=df_mapa,
            get_position='[longitud, latitud]',
            opacity=0.9
        )

        st.pydeck_chart(
            pdk.Deck(
                layers=[heatmap],
                initial_view_state=view_state,
                map_style="dark"
            ),
            use_container_width=True
        )

        st.markdown("""
        <div class="descripcion-mapa">
        <b>¿Qué representa este mapa?</b><br><br>

        El mapa de calor identifica las zonas con mayor concentración de escuelas.

        Las áreas más brillantes representan alta densidad educativa,
        mientras que las zonas oscuras muestran baja cobertura territorial.
        </div>
        """, unsafe_allow_html=True)

    # ==========================================
    # HEXAGONOS
    # ==========================================

    elif mapa == "⬢ Mapa Hexagonal":

        hex_layer = pdk.Layer(
            "HexagonLayer",
            data=df_mapa,
            get_position='[longitud, latitud]',
            radius=12000,
            elevation_scale=80,
            elevation_range=[0, 5000],
            pickable=True,
            extruded=True
        )

        st.pydeck_chart(
            pdk.Deck(
                layers=[hex_layer],
                initial_view_state=view_state,
                map_style="light"
            ),
            use_container_width=True
        )

        st.markdown("""
        <div class="descripcion-mapa">
        <b>¿Qué representa este mapa?</b><br><br>

        Los hexágonos muestran agrupamientos espaciales y concentración territorial.

        La altura de cada hexágono representa el número de escuelas
        presentes en esa zona geográfica.
        </div>
        """, unsafe_allow_html=True)

    # ==========================================
    # CLUSTERS
    # ==========================================

    elif mapa == "🧠 Clusters Inteligentes":

        cluster_layer = pdk.Layer(
            "ScatterplotLayer",
            data=df_mapa,
            get_position='[longitud, latitud]',
            get_fill_color='[cluster * 40, 120, 220, 200]',
            get_radius=2600,
            pickable=True
        )

        st.pydeck_chart(
            pdk.Deck(
                layers=[cluster_layer],
                initial_view_state=view_state,
                tooltip=tooltip,
                map_style="road"
            ),
            use_container_width=True
        )

        st.markdown("""
        <div class="descripcion-mapa">
        <b>¿Qué representa este mapa?</b><br><br>

        Este mapa identifica agrupamientos automáticos de escuelas
        utilizando el algoritmo DBSCAN.

        Cada color representa un cluster territorial diferente.
        </div>
        """, unsafe_allow_html=True)

    # ==========================================
    # 3D
    # ==========================================

    elif mapa == "🏙️ Visualización 3D":

        column_layer = pdk.Layer(
            "ColumnLayer",
            data=df_mapa,
            get_position='[longitud, latitud]',
            get_elevation='prioridad * 1200',
            elevation_scale=1,
            radius=1800,
            get_fill_color='color',
            pickable=True,
            extruded=True
        )

        st.pydeck_chart(
            pdk.Deck(
                layers=[column_layer],
                initial_view_state=view_state,
                tooltip=tooltip,
                map_style="dark"
            ),
            use_container_width=True
        )

        st.markdown("""
        <div class="descripcion-mapa">
        <b>¿Qué representa este mapa?</b><br><br>

        La altura de las columnas representa prioridad territorial educativa.

        Las columnas más altas indican zonas estratégicas
        para análisis y toma de decisiones.
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# ANALITICA
# =========================================================

elif menu == "📊 Analítica":

    col1, col2 = st.columns(2)

    with col1:

        sostenimiento_df = (
            df_filtrado["sostenimiento"]
            .value_counts()
            .reset_index()
        )

        sostenimiento_df.columns = [
            "Sostenimiento",
            "Total"
        ]

        fig1 = px.pie(
            sostenimiento_df,
            names="Sostenimiento",
            values="Total",
            hole=0.5
        )

        fig1.update_layout(
            height=600,
            font_size=18
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    with col2:

        nivel_df = (
            df_filtrado["subnivel"]
            .value_counts()
            .reset_index()
        )

        nivel_df.columns = [
            "Nivel",
            "Total"
        ]

        fig2 = px.bar(
            nivel_df,
            x="Nivel",
            y="Total",
            text_auto=True,
            color="Total"
        )

        fig2.update_layout(
            height=600,
            font_size=18
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

# =========================================================
# INTELIGENCIA TERRITORIAL
# =========================================================

elif menu == "🧠 Inteligencia Territorial":

    municipios_top = (
        df_filtrado["municipio"]
        .value_counts()
        .head(20)
        .reset_index()
    )

    municipios_top.columns = [
        "Municipio",
        "Escuelas"
    ]

    fig3 = px.bar(
        municipios_top,
        x="Escuelas",
        y="Municipio",
        orientation="h",
        text_auto=True,
        color="Escuelas"
    )

    fig3.update_layout(
        height=700,
        font_size=18
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

# =========================================================
# TABLA
# =========================================================

elif menu == "📋 Base de Datos":

    st.dataframe(
        df_filtrado[
            [
                "cct",
                "nombre",
                "municipio",
                "localidad",
                "subnivel",
                "sostenimiento",
                "ambito",
                "turno",
                "servicio"
            ]
        ],
        use_container_width=True,
        height=700
    )

    csv = (
        df_filtrado
        .to_csv(index=False)
        .encode("utf-8")
    )

    st.download_button(
        label="⬇️ Descargar CSV",
        data=csv,
        file_name="escuelas_oaxaca.csv",
        mime="text/csv"
    )