"""Usa o modelo salvo para estimar o risco de falha de novas leituras de sensores.

Uso pela linha de comando:
    python src/predict.py caminho/novas_leituras.csv

O CSV precisa ter as colunas: tipo, temp_ar_k, temp_processo_k, rotacao_rpm,
torque_nm, desgaste_ferramenta_min.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from features import ATRIBUTO_CATEGORICO, ATRIBUTOS_NUMERICOS  # noqa: E402

CAMINHO_MODELO = Path(__file__).resolve().parents[1] / "models" / "modelo_falha.joblib"
RISCO_MODERADO = 0.03  # abaixo do limiar, mas bem acima da taxa típica de falha


def prever(leituras: pd.DataFrame, caminho_modelo=CAMINHO_MODELO) -> pd.DataFrame:
    """Devolve a probabilidade de falha e a recomendação para cada leitura."""
    artefato = joblib.load(caminho_modelo)
    pipeline, limiar = artefato["pipeline"], artefato["limiar"]

    faltando = set(ATRIBUTOS_NUMERICOS + [ATRIBUTO_CATEGORICO]) - set(leituras.columns)
    if faltando:
        raise ValueError(f"Colunas ausentes: {sorted(faltando)}")

    entrada = leituras[ATRIBUTOS_NUMERICOS + [ATRIBUTO_CATEGORICO]]
    prob = pipeline.predict_proba(entrada)[:, 1]
    resultado = leituras.copy()
    resultado["prob_falha"] = prob.round(4)
    resultado["recomendacao"] = [
        "Risco elevado de falha: priorizar inspeção" if p >= limiar
        else "Risco moderado: acompanhar de perto" if p >= RISCO_MODERADO
        else "Provavelmente sem falha: manter monitoramento"
        for p in prob
    ]
    return resultado


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(prever(pd.read_csv(sys.argv[1])).to_string(index=False))
