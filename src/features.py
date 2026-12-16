"""Carga dos dados e engenharia de atributos para o dataset AI4I 2020."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_DADOS = RAIZ / "data" / "raw" / "ai4i2020.csv"

# Nomes curtos para as colunas originais
RENOMEAR = {
    "Air temperature [K]": "temp_ar_k",
    "Process temperature [K]": "temp_processo_k",
    "Rotational speed [rpm]": "rotacao_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "desgaste_ferramenta_min",
    "Type": "tipo",
    "Machine failure": "falha",
}

ATRIBUTOS_NUMERICOS = [
    "temp_ar_k",
    "temp_processo_k",
    "rotacao_rpm",
    "torque_nm",
    "desgaste_ferramenta_min",
]
ATRIBUTO_CATEGORICO = "tipo"
ALVO = "falha"

# Colunas que só existem DEPOIS da falha (modo de falha) ou que são identificadores.
# Usá-las como entrada seria vazamento de dados (data leakage).
MODOS_DE_FALHA = ["TWF", "HDF", "PWF", "OSF", "RNF"]
IDENTIFICADORES = ["UDI", "Product ID"]


def carregar_dados(caminho=CAMINHO_DADOS) -> pd.DataFrame:
    """Lê o CSV original e padroniza os nomes das colunas."""
    df = pd.read_csv(caminho, encoding="utf-8-sig")
    return df.rename(columns=RENOMEAR)


def separar_x_y(df: pd.DataFrame):
    """Remove identificadores e modos de falha e separa entradas (X) e alvo (y)."""
    X = df[ATRIBUTOS_NUMERICOS + [ATRIBUTO_CATEGORICO]].copy()
    y = df[ALVO].astype(int)
    return X, y


class AtributosFisicos(BaseEstimator, TransformerMixin):
    """Cria atributos com significado físico a partir das leituras dos sensores.

    - potencia_w: potência mecânica = torque x velocidade angular (W)
    - dif_temp_k: diferença entre a temperatura do processo e a do ar (K)
    - desgaste_x_torque: esforço acumulado na ferramenta (min x Nm)

    São grandezas que aparecem na descrição dos mecanismos de falha do dataset
    (dissipação de calor, potência e sobrecarga). Calculadas linha a linha,
    não aprendem nada dos dados, então não causam vazamento.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["potencia_w"] = X["torque_nm"] * X["rotacao_rpm"] * 2 * np.pi / 60
        X["dif_temp_k"] = X["temp_processo_k"] - X["temp_ar_k"]
        X["desgaste_x_torque"] = X["desgaste_ferramenta_min"] * X["torque_nm"]
        return X

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else []
        return np.array(base + ["potencia_w", "dif_temp_k", "desgaste_x_torque"])
