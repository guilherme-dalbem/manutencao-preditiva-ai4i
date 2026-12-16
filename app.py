"""App Streamlit: risco de falha de máquinas a partir de leituras de sensores.

Executar localmente:
    streamlit run app.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

RAIZ = Path(__file__).resolve().parent
RISCO_MODERADO = 0.03  # abaixo do limiar, mas bem acima da taxa típica de falha
sys.path.append(str(RAIZ / "src"))
from features import (  # noqa: E402
    ATRIBUTO_CATEGORICO,
    ATRIBUTOS_NUMERICOS,
    AtributosFisicos,
)

URL_REPO = "https://github.com/guilherme-dalbem/manutencao-preditiva-ai4i"
URL_LINKEDIN = "https://www.linkedin.com/in/guilhermedalbem"
COLUNAS = ATRIBUTOS_NUMERICOS + [ATRIBUTO_CATEGORICO]

st.set_page_config(page_title="Manutenção preditiva", page_icon="🛠️", layout="wide")

# ---------------------------------------------------------------- textos (PT/EN)
TEXTOS = {
    "pt": {
        "titulo": "🛠️ Manutenção preditiva: risco de falha da máquina",
        "subtitulo": "Ajuste as leituras dos sensores e veja a probabilidade de falha estimada por um modelo XGBoost treinado com o dataset AI4I 2020.",
        "sensores": "Leituras dos sensores",
        "cenarios": "Cenários de exemplo",
        "tipo": "Tipo de produto (L = baixa, M = média, H = alta qualidade)",
        "temp_ar_k": "Temperatura do ar [K]",
        "temp_processo_k": "Temperatura do processo [K]",
        "rotacao_rpm": "Rotação [rpm]",
        "torque_nm": "Torque [Nm]",
        "desgaste_ferramenta_min": "Desgaste da ferramenta [min]",
        "aba_individual": "Previsão",
        "aba_lote": "Previsão em lote (CSV)",
        "aba_sobre": "Sobre o modelo",
        "prob": "Probabilidade de falha",
        "limiar": "Limiar de decisão",
        "alto": "⚠️ Risco elevado de falha: priorizar inspeção.",
        "moderado": "🔶 Risco moderado: abaixo do limiar de inspeção, mas vale acompanhar de perto.",
        "baixo": "✅ Provavelmente sem falha: manter monitoramento.",
        "aviso": "O modelo prioriza inspeções; ele não substitui a avaliação da equipe de manutenção.",
        "fisicos": "Grandezas físicas calculadas",
        "potencia_w": "Potência [W]",
        "dif_temp_k": "Dif. temperatura [K]",
        "desgaste_x_torque": "Desgaste × torque",
        "explicacao": "Por que o modelo chegou nesse resultado?",
        "explicacao_txt": "Contribuição de cada atributo para esta previsão (valores SHAP do XGBoost, em log-odds). Barras vermelhas aumentam o risco; azuis diminuem.",
        "lote_txt": "Envie um CSV com as colunas `tipo`, `temp_ar_k`, `temp_processo_k`, `rotacao_rpm`, `torque_nm` e `desgaste_ferramenta_min`.",
        "lote_exemplo": "Baixar CSV de exemplo",
        "lote_upload": "Arquivo CSV",
        "lote_erro": "Colunas ausentes no arquivo: ",
        "lote_resumo": "{n} máquinas analisadas, {k} com risco elevado de falha.",
        "lote_baixar": "Baixar resultado",
        "rec_alto": "Risco elevado: priorizar inspeção",
        "rec_moderado": "Risco moderado: acompanhar",
        "rec_baixo": "Provavelmente sem falha",
        "rodape": "Projeto de portfólio de [Guilherme Dalbem]({li}) · [código no GitHub]({repo})",
    },
    "en": {
        "titulo": "🛠️ Predictive maintenance: machine failure risk",
        "subtitulo": "Adjust the sensor readings and see the failure probability estimated by an XGBoost model trained on the AI4I 2020 dataset.",
        "sensores": "Sensor readings",
        "cenarios": "Example scenarios",
        "tipo": "Product type (L = low, M = medium, H = high quality)",
        "temp_ar_k": "Air temperature [K]",
        "temp_processo_k": "Process temperature [K]",
        "rotacao_rpm": "Rotational speed [rpm]",
        "torque_nm": "Torque [Nm]",
        "desgaste_ferramenta_min": "Tool wear [min]",
        "aba_individual": "Prediction",
        "aba_lote": "Batch prediction (CSV)",
        "aba_sobre": "About the model",
        "prob": "Failure probability",
        "limiar": "Decision threshold",
        "alto": "⚠️ High failure risk: prioritize inspection.",
        "moderado": "🔶 Moderate risk: below the inspection threshold, but worth watching closely.",
        "baixo": "✅ Probably no failure: keep monitoring.",
        "aviso": "The model prioritizes inspections; it does not replace the maintenance team's judgment.",
        "fisicos": "Computed physical quantities",
        "potencia_w": "Power [W]",
        "dif_temp_k": "Temp. difference [K]",
        "desgaste_x_torque": "Wear × torque",
        "explicacao": "Why did the model reach this result?",
        "explicacao_txt": "Contribution of each feature to this prediction (XGBoost SHAP values, in log-odds). Red bars increase risk; blue bars decrease it.",
        "lote_txt": "Upload a CSV with the columns `tipo`, `temp_ar_k`, `temp_processo_k`, `rotacao_rpm`, `torque_nm` and `desgaste_ferramenta_min`.",
        "lote_exemplo": "Download example CSV",
        "lote_upload": "CSV file",
        "lote_erro": "Missing columns in the file: ",
        "lote_resumo": "{n} machines scored, {k} with high failure risk.",
        "lote_baixar": "Download results",
        "rec_alto": "High risk: prioritize inspection",
        "rec_moderado": "Moderate risk: watch closely",
        "rec_baixo": "Probably no failure",
        "rodape": "Portfolio project by [Guilherme Dalbem]({li}) · [code on GitHub]({repo})",
    },
}

CENARIOS = {
    "pt": {
        "Operação normal": dict(tipo="M", temp_ar_k=300.0, temp_processo_k=310.0, rotacao_rpm=1500, torque_nm=40.0, desgaste_ferramenta_min=50),
        "Potência fora da faixa": dict(tipo="L", temp_ar_k=298.9, temp_processo_k=309.1, rotacao_rpm=2861, torque_nm=4.6, desgaste_ferramenta_min=143),
        "Sobrecarga na ferramenta": dict(tipo="L", temp_ar_k=301.5, temp_processo_k=310.3, rotacao_rpm=1400, torque_nm=58.0, desgaste_ferramenta_min=225),
        "Dissipação de calor": dict(tipo="L", temp_ar_k=303.0, temp_processo_k=311.2, rotacao_rpm=1350, torque_nm=52.0, desgaste_ferramenta_min=100),
        "Ferramenta muito desgastada": dict(tipo="M", temp_ar_k=300.0, temp_processo_k=310.0, rotacao_rpm=1550, torque_nm=38.0, desgaste_ferramenta_min=230),
    },
}
CENARIOS["en"] = dict(zip(
    ["Normal operation", "Power out of range", "Tool overstrain", "Heat dissipation", "Heavily worn tool"],
    CENARIOS["pt"].values(),
))

# Faixas dos controles (cobrem o intervalo observado no dataset)
FAIXAS = {
    "temp_ar_k": (295.0, 305.0, 0.1),
    "temp_processo_k": (305.0, 314.0, 0.1),
    "rotacao_rpm": (1150, 2900, 10),
    "torque_nm": (3.0, 77.0, 0.5),
    "desgaste_ferramenta_min": (0, 260, 1),
}


# ---------------------------------------------------------------- modelo
CAMINHO_MODELO = RAIZ / "models" / "modelo_falha.joblib"


@st.cache_resource
def carregar_modelo(versao: float):
    """Carrega o pipeline salvo; se não for compatível com o ambiente, treina de novo.

    `versao` (data de modificação do arquivo) faz o cache ser renovado quando o modelo muda.
    """
    try:
        artefato = joblib.load(RAIZ / "models" / "modelo_falha.joblib")
        artefato["pipeline"].predict_proba(pd.DataFrame([CENARIOS["pt"]["Operação normal"]])[COLUNAS])
        return artefato
    except Exception:
        from train import main as treinar

        treinar()
        return joblib.load(RAIZ / "models" / "modelo_falha.joblib")


def contribuicoes(pipeline, entrada: pd.DataFrame, t: dict) -> pd.Series:
    """Valores SHAP (log-odds) do XGBoost para uma previsão, agregando o tipo de produto."""
    prep = pipeline[:-1]
    matriz = prep.transform(entrada)
    nomes = list(prep[-1].get_feature_names_out())
    booster = pipeline[-1].get_booster()
    valores = booster.predict(xgb.DMatrix(matriz, feature_names=nomes), pred_contribs=True)[0][:-1]
    serie = pd.Series(valores, index=[n.split("__", 1)[1] for n in nomes])
    tipo = serie.filter(like="tipo_").sum()
    serie = serie.drop(serie.filter(like="tipo_").index)
    serie[ATRIBUTO_CATEGORICO] = tipo
    rotulos = {**{k: t[k] for k in ATRIBUTOS_NUMERICOS + ["potencia_w", "dif_temp_k", "desgaste_x_torque"]},
               ATRIBUTO_CATEGORICO: t["tipo"]}
    return serie.rename(index=rotulos)


def texto_probabilidade(prob: float, idioma: str) -> str:
    """Abaixo de 1% o modelo é menos preciso (tende a subestimar), então não mostra o valor exato."""
    if prob < 0.01:
        return "< 1%"
    texto = f"{prob:.0%}" if prob >= 0.1 else f"{prob:.1%}"
    return texto.replace(".", ",") if idioma == "pt" else texto


def grafico_probabilidade(prob: float, limiar: float, t: dict, idioma: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge",
        value=prob * 100,
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#d62728" if prob >= limiar else ("#ff9f1c" if prob >= RISCO_MODERADO else "#2ca02c")},
            "threshold": {"line": {"color": "black", "width": 3}, "value": limiar * 100},
            "steps": [{"range": [0, limiar * 100], "color": "#eef6ee"},
                      {"range": [limiar * 100, 100], "color": "#fbeaea"}],
        },
        title={"text": t["prob"]},
    ))
    fig.add_annotation(text=texto_probabilidade(prob, idioma), x=0.5, y=0.12, xref="paper", yref="paper",
                       showarrow=False, font=dict(size=46))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def grafico_contribuicoes(serie: pd.Series) -> go.Figure:
    serie = serie.reindex(serie.abs().sort_values().index)
    fig = go.Figure(go.Bar(
        x=serie.values, y=serie.index, orientation="h",
        marker_color=["#d62728" if v > 0 else "#1f77b4" for v in serie.values],
        hovertemplate="%{y}: %{x:+.2f}<extra></extra>",
    ))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="log-odds", xaxis_zeroline=True)
    return fig


# ---------------------------------------------------------------- interface
idioma = st.sidebar.radio("Idioma / Language", ["pt", "en"], format_func=lambda x: {"pt": "Português", "en": "English"}[x], horizontal=True)
t = TEXTOS[idioma]
artefato = carregar_modelo(CAMINHO_MODELO.stat().st_mtime if CAMINHO_MODELO.exists() else 0.0)
pipeline, limiar = artefato["pipeline"], artefato["limiar"]

# Cenário escolhido preenche os controles
st.sidebar.subheader(t["cenarios"])
nomes_cenarios = list(CENARIOS[idioma].keys())
for i, nome in enumerate(nomes_cenarios):
    if st.sidebar.button(nome, key=f"cenario_{i}", width="stretch"):
        for campo, valor in list(CENARIOS["pt"].values())[i].items():
            st.session_state[campo] = valor

st.sidebar.subheader(t["sensores"])
for campo, valor in CENARIOS["pt"]["Operação normal"].items():
    st.session_state.setdefault(campo, valor)

leitura = {
    "tipo": st.sidebar.selectbox(t["tipo"], ["L", "M", "H"], key="tipo"),
}
for campo, (minimo, maximo, passo) in FAIXAS.items():
    leitura[campo] = st.sidebar.slider(t[campo], minimo, maximo, step=passo, key=campo)

st.title(t["titulo"])
st.caption(t["subtitulo"])

aba1, aba2, aba3 = st.tabs([t["aba_individual"], t["aba_lote"], t["aba_sobre"]])

with aba1:
    entrada = pd.DataFrame([leitura])[COLUNAS]
    prob = float(pipeline.predict_proba(entrada)[0, 1])

    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(grafico_probabilidade(prob, limiar, t, idioma), width="stretch")
        if prob >= limiar:
            st.error(t["alto"])
        elif prob >= RISCO_MODERADO:
            st.warning(t["moderado"])
        else:
            st.success(t["baixo"])
        st.caption(f"{t['limiar']}: {limiar:.0%}. {t['aviso']}")
    with col2:
        st.subheader(t["fisicos"])
        fis = AtributosFisicos().transform(entrada).iloc[0]
        m1, m2, m3 = st.columns(3)
        fmt = (lambda v, d: f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")) if idioma == "pt" \
            else (lambda v, d: f"{v:,.{d}f}")
        m1.metric(t["potencia_w"], fmt(fis["potencia_w"], 0))
        m2.metric(t["dif_temp_k"], fmt(fis["dif_temp_k"], 1))
        m3.metric(t["desgaste_x_torque"], fmt(fis["desgaste_x_torque"], 0))

    st.subheader(t["explicacao"])
    st.caption(t["explicacao_txt"])
    st.plotly_chart(grafico_contribuicoes(contribuicoes(pipeline, entrada, t)), width="stretch")

with aba2:
    st.markdown(t["lote_txt"])
    exemplo = RAIZ / "data" / "exemplo_novas_leituras.csv"
    st.download_button(t["lote_exemplo"], exemplo.read_bytes(), file_name="exemplo_novas_leituras.csv", mime="text/csv")
    arquivo = st.file_uploader(t["lote_upload"], type="csv")
    if arquivo is not None:
        lote = pd.read_csv(arquivo)
        faltando = sorted(set(COLUNAS) - set(lote.columns))
        if faltando:
            st.error(t["lote_erro"] + ", ".join(faltando))
        else:
            probs = pipeline.predict_proba(lote[COLUNAS])[:, 1]
            resultado = lote.assign(
                prob_falha=probs.round(3),
                recomendacao=np.select([probs >= limiar, probs >= RISCO_MODERADO],
                                       [t["rec_alto"], t["rec_moderado"]], t["rec_baixo"]),
            ).sort_values("prob_falha", ascending=False)
            st.info(t["lote_resumo"].format(n=len(resultado), k=int((probs >= limiar).sum())))
            st.dataframe(resultado, width="stretch", hide_index=True)
            st.download_button(t["lote_baixar"], resultado.to_csv(index=False).encode("utf-8"),
                               file_name="previsoes.csv", mime="text/csv")

with aba3:
    if idioma == "pt":
        st.markdown(f"""
**Modelo:** XGBoost em um pipeline do scikit-learn, com três atributos físicos criados a partir dos sensores
(potência, diferença de temperatura e desgaste × torque).

**Dados:** [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
(UCI, CC BY 4.0): 10.000 registros sintéticos de uma fresadora, 3,4% com falha.

**Desempenho no conjunto de teste (2.000 máquinas):**

| Métrica | Valor |
| --- | --- |
| Falhas detectadas (recall) | 87% (59 de 68) |
| Precisão dos alertas | 71% |
| PR-AUC | 0,894 |
| Máquinas enviadas para inspeção | 4,2% |

**Probabilidades calibradas:** o risco mostrado corresponde à frequência real de falhas (quando o modelo diz 20%, cerca de 20% falham). Abaixo de 1% o modelo tende a subestimar um pouco, por isso o app mostra apenas "< 1%".

**Limiar de decisão ({limiar:.0%})** escolhido minimizando o custo, com a premissa de que perder uma falha custa 10 vezes mais que uma inspeção. Com probabilidades calibradas, o valor teórico é 1/(1+10) ≈ 9%.

**Limitações:** o dataset é sintético e a relação de custos é ilustrativa. A análise completa está no [repositório]({URL_REPO}).
""")
    else:
        st.markdown(f"""
**Model:** XGBoost in a scikit-learn pipeline, with three physics-based features derived from the sensors
(power, temperature difference and wear × torque).

**Data:** [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
(UCI, CC BY 4.0): 10,000 synthetic records from a milling machine, 3.4% failures.

**Test set performance (2,000 machines):**

| Metric | Value |
| --- | --- |
| Failures caught (recall) | 87% (59 of 68) |
| Alert precision | 71% |
| PR-AUC | 0.894 |
| Machines sent to inspection | 4.2% |

**Calibrated probabilities:** the displayed risk matches the observed failure rate (when the model says 20%, about 20% fail). Below 1% the model tends to slightly underestimate, so the app only shows "< 1%".

**Decision threshold ({limiar:.0%})** chosen by minimizing cost, assuming a missed failure costs 10 times more than an inspection. With calibrated probabilities, the theoretical value is 1/(1+10) ≈ 9%.

**Limitations:** the dataset is synthetic and the cost ratio is illustrative. Full analysis in the [repository]({URL_REPO}).
""")

st.divider()
st.caption(t["rodape"].format(li=URL_LINKEDIN, repo=URL_REPO))
