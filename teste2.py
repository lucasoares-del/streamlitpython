# ----------------------------
# Imports principais
# ----------------------------
import os
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sqlalchemy import create_engine, text

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

import statsmodels.api as sm
import pymc as pm
import arviz as az

# ----------------------------
# Conexão com PostgreSQL
# ----------------------------
user = "data_iesb"
password = "iesb"
host = "bigdata.dataiesb.com"
port = 5432
database = "iesb"
schema = "public"

engine = create_engine(f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}")

with engine.connect() as conn:
    conn.execute(text(f"SET search_path TO {schema};"))
    conn.commit()

# ----------------------------
# Carregar dados
# ----------------------------
enem = pd.read_sql_table(
    table_name="ed_enem_2024_resultados_amos_per",
    con=engine,
    schema=schema
)

# ----------------------------
# Dashboard Streamlit
# ----------------------------
st.title("Dashboard ENEM - Análise de Notas por Região e Município")

# ----------------------------
# Filtros
# ----------------------------
st.sidebar.header("Filtros")

regioes_options = ["Todos"] + list(enem['regiao_nome_prova'].unique())
regioes = st.sidebar.multiselect("Selecione a região", options=regioes_options, default=["Todos"])
df_filtrado_regiao = enem.copy() if "Todos" in regioes else enem[enem['regiao_nome_prova'].isin(regioes)]

municipios_options = ["Todos"] + list(df_filtrado_regiao['no_municipio_prova'].unique())
municipios = st.sidebar.multiselect("Selecione o município", options=municipios_options, default=["Todos"])
df_filtrado = df_filtrado_regiao.copy() if "Todos" in municipios else df_filtrado_regiao[df_filtrado_regiao['no_municipio_prova'].isin(municipios)]

# ----------------------------
# Estatísticas descritivas
# ----------------------------
st.subheader("Medidas descritivas das notas")
notas_cols = ['nota_cn_ciencias_da_natureza','nota_ch_ciencias_humanas','nota_lc_linguagens_e_codigos',
              'nota_mt_matematica','nota_redacao','nota_media_5_notas']
st.write(df_filtrado[notas_cols].describe())

# ----------------------------
# Histogramas
# ----------------------------
st.subheader("Histograma das notas")
nota_escolhida = st.selectbox("Escolha a nota para visualizar o histograma", options=notas_cols)
fig_hist = px.histogram(df_filtrado, x=nota_escolhida, nbins=30, color="regiao_nome_prova",
                        marginal="box", title=f"Distribuição da {nota_escolhida}")
st.plotly_chart(fig_hist)

# ----------------------------
# Scatter plot
# ----------------------------
st.subheader("Scatter plot interativo")
x_axis = st.selectbox("Eixo X", options=notas_cols, index=0)
y_axis = st.selectbox("Eixo Y", options=notas_cols, index=1)
fig_scatter = px.scatter(df_filtrado, x=x_axis, y=y_axis, color="regiao_nome_prova",
                         hover_data=['no_municipio_prova','regiao_nome_prova'])
st.plotly_chart(fig_scatter)

# ----------------------------
# Imputação RandomForest
# ----------------------------
df_naorespondeu = enem[enem['tp_dependencia_adm_esc'].str.strip() == "Não Respondeu"]
df_validos = enem[~enem['tp_dependencia_adm_esc'].str.strip().isin(["Não Respondeu"])]

features = ['nota_cn_ciencias_da_natureza','nota_ch_ciencias_humanas','nota_lc_linguagens_e_codigos',
            'nota_mt_matematica','nota_redacao','sg_uf_prova','municipio_capital_uf_prova']

X = df_validos[features].copy()
y = df_validos['tp_dependencia_adm_esc'].str.strip()

le_uf = LabelEncoder()
X['sg_uf_prova'] = le_uf.fit_transform(X['sg_uf_prova'])
le_mun = LabelEncoder()
X['municipio_capital_uf_prova'] = le_mun.fit_transform(X['municipio_capital_uf_prova'])
le_target = LabelEncoder()
y = le_target.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

# Preencher valores "Não Respondeu"
X_naorespondeu = df_naorespondeu[features].copy()
X_naorespondeu['sg_uf_prova'] = le_uf.transform(X_naorespondeu['sg_uf_prova'])
X_naorespondeu['municipio_capital_uf_prova'] = le_mun.transform(X_naorespondeu['municipio_capital_uf_prova'])
df_naorespondeu['tp_dependencia_adm_esc'] = le_target.inverse_transform(clf.predict(X_naorespondeu))
enem_imputado = pd.concat([df_validos, df_naorespondeu])
enem_imputado['tp_dependencia_adm_esc'] = enem_imputado['tp_dependencia_adm_esc'].str.strip()
enem_imputado['tp_dependencia_adm_esc'] = enem_imputado['tp_dependencia_adm_esc'].replace(['Federal','Estadual','Municipal'], 'Publica')

# ----------------------------
# Regressão Logística Frequentista
# ----------------------------
features_model = ['nota_cn_ciencias_da_natureza','nota_ch_ciencias_humanas','nota_lc_linguagens_e_codigos',
                  'nota_mt_matematica','nota_redacao']
X = enem_imputado[features_model].copy()
y = enem_imputado['tp_dependencia_adm_esc'].str.strip()
y_enc = le_target.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_const = sm.add_constant(X_train_scaled)
X_test_const = sm.add_constant(X_test_scaled)
model = sm.Logit(y_train, X_train_const)
result = model.fit(disp=False)

# Coeficientes
params_df = pd.DataFrame(result.params, columns=['coef'])

# Intervalos de confiança
conf_df = pd.DataFrame(result.conf_int(), columns=['IC_lower', 'IC_upper'])

# Concatenar
summary_df = pd.concat([params_df, conf_df], axis=1)

st.subheader("=== Regressão Logística Frequentista ===")
st.dataframe(summary_df)

y_pred_freq = result.predict(X_test_const) >= 0.5
report = classification_report(y_test, y_pred_freq, target_names=le_target.classes_, output_dict=True)
st.subheader("Classificação Frequentista")
st.dataframe(pd.DataFrame(report).transpose())

# ----------------------------
# Regressão Logística Bayesiana (offline)
# ----------------------------
import streamlit as st
import arviz as az

st.title("Resultados Regressão Logística Bayesiana")
trace = az.from_netcdf("C:/Users/lucam/Documents/Python_VS/P1_IB/trace_bayes_logistic.nc")
summary_bayes = az.summary(trace, var_names=['coefs', 'intercept'])
st.dataframe(summary_bayes)

import streamlit as st
import plotly.graph_objects as go
import numpy as np

st.subheader("Influência das notas do ENEM na probabilidade da escola ser Pública")

# Nomes das notas
features = ['Ciências da Natureza', 'Ciências Humanas', 'Linguagens', 'Matemática', 'Redação']

# Valores do trace Bayesiano (substitua pelos seus reais)
coef_mean = [-1.14, -0.016, 0.03, -0.38, -0.55]
hdi_lower = [-1.22, -0.11, -0.06, -0.49, -0.62]
hdi_upper = [-1.05, 0.064, 0.116, -0.25, -0.475]

# Cálculo do erro para Plotly (barra de incerteza)
error_y = [np.array(coef_mean) - np.array(hdi_lower), 
           np.array(hdi_upper) - np.array(coef_mean)]

# Criar gráfico
fig = go.Figure()

fig.add_trace(go.Bar(
    x=features,
    y=coef_mean,
    error_y=dict(type='data', symmetric=False, array=error_y[1], arrayminus=error_y[0]),
    marker_color='skyblue'
))

fig.add_hline(y=0, line_dash="dash", line_color="black")  # linha zero
fig.update_layout(
    yaxis_title="Efeito sobre chance de ser Pública",
    xaxis_title="Notas do ENEM",
    title="Influência das notas do ENEM na probabilidade de escola ser Pública",
    template="plotly_white"
)

st.plotly_chart(fig)