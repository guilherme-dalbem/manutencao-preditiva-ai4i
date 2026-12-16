"""Definição dos pipelines comparados no projeto."""

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from features import ATRIBUTO_CATEGORICO, ATRIBUTOS_NUMERICOS, AtributosFisicos

SEMENTE = 42
NUM_FISICOS = ["potencia_w", "dif_temp_k", "desgaste_x_torque"]


def _preprocessador(com_fisicos: bool, escalar: bool) -> ColumnTransformer:
    numericos = ATRIBUTOS_NUMERICOS + (NUM_FISICOS if com_fisicos else [])
    passo_num = StandardScaler() if escalar else "passthrough"
    return ColumnTransformer(
        [
            ("num", passo_num, numericos),
            ("cat", OneHotEncoder(handle_unknown="ignore"), [ATRIBUTO_CATEGORICO]),
        ]
    )


def montar_pipeline(nome: str, razao_classes: float = 1.0, n_componentes: int = 4) -> Pipeline:
    """Cria um pipeline completo (atributos -> pré-processamento -> modelo).

    razao_classes = negativos / positivos. Só é usado pela variante
    "xgboost_fisicos_ponderado" (scale_pos_weight), mantida para mostrar no notebook
    como o peso de classes distorce as probabilidades. O modelo final não usa peso:
    o desbalanceamento é tratado pelo limiar de decisão.
    """
    if nome == "reg_logistica":
        passos = [
            ("prep", _preprocessador(com_fisicos=False, escalar=True)),
            ("modelo", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ]
    elif nome == "reg_logistica_pca":
        passos = [
            ("prep", _preprocessador(com_fisicos=False, escalar=True)),
            ("pca", PCA(n_components=n_componentes, random_state=SEMENTE)),
            ("modelo", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ]
    elif nome == "reg_logistica_fisicos":
        passos = [
            ("fisicos", AtributosFisicos()),
            ("prep", _preprocessador(com_fisicos=True, escalar=True)),
            ("modelo", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ]
    elif nome == "random_forest":
        passos = [
            ("prep", _preprocessador(com_fisicos=False, escalar=False)),
            (
                "modelo",
                RandomForestClassifier(
                    n_estimators=400,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=SEMENTE,
                ),
            ),
        ]
    elif nome in ("xgboost", "xgboost_fisicos", "xgboost_fisicos_ponderado"):
        com_fisicos = nome != "xgboost"
        peso = razao_classes if nome == "xgboost_fisicos_ponderado" else 1.0
        passos = ([("fisicos", AtributosFisicos())] if com_fisicos else []) + [
            ("prep", _preprocessador(com_fisicos=com_fisicos, escalar=False)),
            (
                "modelo",
                XGBClassifier(
                    n_estimators=400,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    scale_pos_weight=peso,
                    eval_metric="aucpr",
                    n_jobs=2,
                    random_state=SEMENTE,
                ),
            ),
        ]
    else:
        raise ValueError(f"Modelo desconhecido: {nome}")
    return Pipeline(passos)


NOMES_MODELOS = [
    "reg_logistica",
    "reg_logistica_pca",
    "reg_logistica_fisicos",
    "random_forest",
    "xgboost",
    "xgboost_fisicos",
]
