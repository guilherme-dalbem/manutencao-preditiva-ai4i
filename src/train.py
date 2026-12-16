"""Treina o modelo final (XGBoost + atributos físicos) e salva em models/.

Reproduz, sem o notebook, as etapas de escolha do limiar e de treino final:
    python src/train.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

sys.path.append(str(Path(__file__).resolve().parent))
from features import carregar_dados, separar_x_y  # noqa: E402
from modelos import SEMENTE, montar_pipeline  # noqa: E402

CUSTO_FN, CUSTO_FP = 10, 1  # premissa: perder uma falha custa 10x uma inspeção
SAIDA = Path(__file__).resolve().parents[1] / "models" / "modelo_falha.joblib"


def escolher_limiar(y, prob):
    limiares = np.linspace(0.01, 0.99, 99)
    custos = [
        CUSTO_FP * ((prob >= t) & (y == 0)).sum() + CUSTO_FN * ((prob < t) & (y == 1)).sum()
        for t in limiares
    ]
    return float(limiares[int(np.argmin(custos))])


def main():
    X, y = separar_x_y(carregar_dados())
    X_treino, _, y_treino, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEMENTE
    )
    razao = (y_treino == 0).sum() / (y_treino == 1).sum()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    prob_oof = cross_val_predict(
        montar_pipeline("xgboost_fisicos", razao), X_treino, y_treino, cv=cv, method="predict_proba"
    )[:, 1]
    limiar = escolher_limiar(y_treino.to_numpy(), prob_oof)

    modelo = montar_pipeline("xgboost_fisicos", (y == 0).sum() / (y == 1).sum()).fit(X, y)
    SAIDA.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": modelo, "limiar": limiar}, SAIDA)
    print(f"Modelo salvo em {SAIDA} (limiar = {limiar:.2f})")


if __name__ == "__main__":
    main()
