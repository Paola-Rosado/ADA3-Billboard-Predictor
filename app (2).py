import json
import pandas as pd
import requests
import streamlit as st
from google import genai
from google.genai import types
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

st.set_page_config(page_title='Billboard Hit Predictor', page_icon='🎵')
DATA = 'https://raw.githubusercontent.com/gerrymay/fcaData/refs/heads/master/Billboard/artists_billboard.csv'
NUM = ['durationSeg', 'anioNacimiento']
CAT = ['mood', 'tempo', 'genre', 'artist_type']

@st.cache_resource
def entrenar():
    df = pd.read_csv(DATA)
    X = df[NUM + CAT].copy()
    a, b, y, z = train_test_split(X, df['top'], test_size=.2, random_state=42, stratify=df['top'])
    a, b = a.copy(), b.copy()
    medianas = {}
    categorias = {}
    for c in NUM:
        a[c] = pd.to_numeric(a[c], errors='coerce').where(lambda s: s > 0)
        medianas[c] = a[c].median()
        a[c] = a[c].fillna(medianas[c])
        b[c] = pd.to_numeric(b[c], errors='coerce').where(lambda s: s > 0).fillna(medianas[c])
    for c in CAT:
        categorias[c] = sorted(a[c].dropna().unique().tolist())
        a[c] = pd.Categorical(a[c], categories=categorias[c])
        b[c] = pd.Categorical(b[c], categories=categorias[c])
    a = pd.get_dummies(a, columns=CAT, drop_first=True, dtype=int)
    b = pd.get_dummies(b, columns=CAT, drop_first=True, dtype=int).reindex(columns=a.columns, fill_value=0)
    ab, yb = SMOTE(random_state=42).fit_resample(a, y)
    modelo = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=5, random_state=42)
    modelo.fit(ab, yb)
    return modelo, a.columns.tolist(), categorias, medianas, modelo.score(b, z)

st.title('🎵 Billboard Hit Predictor')
st.write('Consulta una canción y estima si podría ingresar al top de Billboard.')
try:
    modelo, columnas, categorias, medianas, exactitud = entrenar()
except Exception as e:
    st.error(f'No se pudo entrenar el modelo: {e}')
    st.stop()
st.caption(f'Random Forest · Exactitud en prueba: {exactitud:.1%}')
with st.form('consulta'):
    titulo = st.text_input('Nombre de la canción')
    artista = st.text_input('Nombre del artista')
    consultar = st.form_submit_button('Consultar y predecir')
if consultar:
    if not titulo.strip() or not artista.strip():
        st.warning('Ingresa ambos datos.')
        st.stop()
    try:
        r = requests.get('https://itunes.apple.com/search', params={'term': f'{titulo} {artista}', 'entity':'song', 'limit':25}, timeout=20)
        r.raise_for_status()
        cancion = next((x for x in r.json().get('results', []) if x.get('trackName','').casefold() == titulo.strip().casefold() and x.get('artistName','').casefold() == artista.strip().casefold()), None)
        if cancion:
            st.subheader('Información consultada en iTunes')
            if cancion.get('artworkUrl100'): st.image(cancion['artworkUrl100'], width=140)
            st.write(cancion['trackName'], '—', cancion['artistName'])
            st.write('Género:', cancion.get('primaryGenreName','No disponible'))
            if cancion.get('previewUrl'): st.audio(cancion['previewUrl'], format='audio/mp4')
            else: st.info('Vista previa no disponible.')
            if cancion.get('trackViewUrl'): st.markdown(f"[Ver en iTunes]({cancion['trackViewUrl']})")
        else:
            st.warning('No se encontró una coincidencia exacta en iTunes; preview no disponible.')
        client = genai.Client(api_key=st.secrets['GEMINI_API_KEY'])
        prompt = f'''Analiza la canción {titulo!r} de {artista!r}. Datos de iTunes: {json.dumps(cancion or {}, ensure_ascii=False)}. Devuelve un JSON con mood, tempo, genre, artist_type, durationSeg y anioNacimiento. Categorías permitidas: {json.dumps(categorias)}. Selecciona categorías compatibles, usa null para datos numéricos desconocidos y no inventes datos verificables.'''
        with st.spinner('Consultando Gemini...'):
            respuesta = client.models.generate_content(model=st.secrets.get('GEMINI_MODEL','gemini-flash-latest'), contents=prompt, config=types.GenerateContentConfig(response_mime_type='application/json'))
        datos = json.loads(respuesta.text)
        if cancion and cancion.get('trackTimeMillis'): datos['durationSeg'] = cancion['trackTimeMillis']/1000
        st.subheader('Características para el modelo')
        st.dataframe(pd.DataFrame([datos]), hide_index=True)
        st.caption('Gemini estima las características musicales; no constituyen una verificación independiente.')
        entrada = pd.DataFrame([{c: datos.get(c) for c in NUM+CAT}])
        for c in NUM:
            entrada[c] = pd.to_numeric(entrada[c], errors='coerce').where(lambda s:s>0).fillna(medianas[c])
        for c in CAT:
            if entrada[c].iloc[0] not in categorias[c]: raise ValueError(f'Categoría no válida: {c}')
            entrada[c] = pd.Categorical(entrada[c], categories=categorias[c])
        entrada = pd.get_dummies(entrada, columns=CAT, drop_first=True, dtype=int).reindex(columns=columnas, fill_value=0)
        pred = modelo.predict(entrada)[0]
        prob = float(modelo.predict_proba(entrada)[0][list(modelo.classes_).index(1)])
        st.subheader('Resultado de la predicción')
        if pred == 1: st.success('El modelo predice ingreso al top.')
        else: st.warning('El modelo predice que no ingresará al top.')
        st.metric('Puntuación estimada de clase positiva', f'{prob:.1%}')
        st.progress(prob)
        st.caption('Resultado experimental, no es una probabilidad calibrada ni una garantía de éxito.')
    except Exception as e:
        st.error(f'No se pudo completar la consulta: {e}')
st.caption('ADA 3 · Random Forest + Gemini API')
