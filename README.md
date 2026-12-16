# Manutenção preditiva: prevendo falhas de máquinas com dados de sensores

Modelo de machine learning que estima a **probabilidade de falha** de uma máquina a partir de leituras de sensores (temperatura, rotação, torque e desgaste da ferramenta), para que a equipe de manutenção **priorize as inspeções** antes de uma parada não planejada.

**[▶️ Testar o app online](https://manutencao-preditiva-guilherme-dalbem.streamlit.app/)**

> *English summary at the end.*

## Resultado

No conjunto de teste (2.000 máquinas que o modelo nunca viu, 68 delas com falha):

| Métrica | Valor |
| --- | --- |
| Falhas detectadas (recall) | **87%** (59 de 68) |
| Precisão dos alertas | 71% (24 inspeções sem falha) |
| PR-AUC | 0,894 |
| ROC-AUC | 0,985 |
| Máquinas enviadas para inspeção | 83 de 2.000 (4,2%) |

Com a premissa de que **deixar passar uma falha custa 10 vezes mais que uma inspeção**, o modelo reduz o custo total em **83%** em relação a não fazer manutenção preditiva.

![Comparação de modelos](reports/figures/comparacao_modelos.png)

## App interativo

**[Acesse o app aqui](https://manutencao-preditiva-guilherme-dalbem.streamlit.app/)**. Um app em Streamlit permite testar o modelo: você ajusta as leituras dos sensores (ou escolhe um cenário de exemplo) e vê a probabilidade de falha, as grandezas físicas calculadas e **por que o modelo chegou naquele resultado** (valores SHAP do XGBoost). Além de risco alto e baixo, o app sinaliza **risco moderado** (entre 3% e o limiar). Também aceita um CSV com várias máquinas. Disponível em português e inglês.

![App Streamlit](reports/figures/app.png)

Para rodar localmente:

```bash
streamlit run app.py
```

## Principais aprendizados

1. **Conhecimento do domínio vale mais que trocar de algoritmo.** Três atributos com significado físico (potência mecânica, diferença de temperatura e esforço na ferramenta) elevaram a PR-AUC do XGBoost de **0,78 para 0,86** na validação cruzada.
2. **PCA não ajudou.** Com só 8 entradas informativas, reduzir para 5 componentes ou menos derrubou a performance, e o resultado só empatou com o modelo sem PCA a partir de 7 componentes, ou seja, quase sem reduzir nada. O PCA brilha com dezenas ou centenas de variáveis correlacionadas.
3. **Acurácia engana com classes desbalanceadas.** Só 3,4% dos registros têm falha: um modelo que nunca prevê falha teria 96,6% de acurácia. Por isso, a métrica principal é a PR-AUC.
4. **Probabilidade precisa ser confiável, não só a ordem.** Uma primeira versão usava peso de classes (`scale_pos_weight`), que inflava o risco: quando o modelo dizia ~58%, só ~22% falhavam. Sem o peso, as probabilidades passaram a bater com a frequência real (diz 20% → 19% falham), sem perda na detecção.
5. **O limiar de decisão é uma escolha de negócio.** Em vez do 0,5 padrão, o limiar (0,11) foi escolhido minimizando o custo de falsos negativos e falsos positivos, e ficou perto do valor teórico 1/(1+10) ≈ 0,09 que vale para probabilidades calibradas.
6. **Evitar vazamento de dados.** As colunas de modo de falha (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) só existem depois da falha e foram excluídas das entradas.

## Abordagem

| Etapa | O que foi feito |
| --- | --- |
| Dados | [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI): 10.000 registros, 339 falhas |
| Divisão | 80% treino / 20% teste, estratificada; o teste só é usado no fim |
| Pré-processamento | `Pipeline` do scikit-learn com atributos físicos, padronização e one-hot encoding do tipo de produto |
| Desbalanceamento | Tratado no limiar de decisão; sem peso de classes no XGBoost para manter as probabilidades calibradas |
| Modelos comparados | Regressão logística (com e sem PCA), Random Forest e XGBoost (com e sem atributos físicos) |
| Validação | Validação cruzada estratificada de 5 folds, com PR-AUC como métrica principal |
| Calibração | Comparação com e sem peso de classes (curva de calibração e Brier score) |
| Limiar | Minimização de custo nas previsões out-of-fold do treino |
| Interpretação | Importância por permutação no teste |
| Deploy | Pipeline completo salvo com `joblib` e script de previsão |

## Estrutura do repositório

```
├── data/
│   ├── raw/ai4i2020.csv                # dataset original (CC BY 4.0)
│   └── exemplo_novas_leituras.csv      # exemplo de entrada para previsão
├── notebooks/
│   └── manutencao_preditiva.ipynb      # análise completa, do EDA ao deploy
├── src/
│   ├── features.py                     # carga dos dados e atributos físicos
│   ├── modelos.py                      # pipelines comparados
│   ├── train.py                        # treina e salva o modelo final
│   └── predict.py                      # previsão para novas leituras
├── app.py                              # app interativo em Streamlit
├── models/modelo_falha.joblib          # pipeline treinado + limiar
├── reports/figures/                    # gráficos gerados pelo notebook
└── requirements.txt
```

## Como executar

```bash
pip install -r requirements.txt

# treinar o modelo final
python src/train.py

# prever o risco de falha para novas leituras
python src/predict.py data/exemplo_novas_leituras.csv
```

Exemplo de saída:

```
tipo  ...  torque_nm  desgaste_ferramenta_min  prob_falha                                  recomendacao
   L  ...        4.6                      143       0.9563    Risco elevado de falha: priorizar inspeção
   M  ...       40.1                       60       0.0001 Provavelmente sem falha: manter monitoramento
```

O modelo **prioriza** inspeções e fala em probabilidade, não em certeza. Quem decide é a equipe de manutenção.

## Limitações e próximos passos

- O dataset é **sintético**. Em dados reais, seria preciso trabalhar com séries temporais por máquina e dividir os dados por tempo.
- A relação de custos 10:1 é uma **premissa ilustrativa** e precisa ser validada com a área de negócio.
- Abaixo de 1%, o modelo ainda subestima um pouco o risco; por isso o app mostra apenas "< 1%" nessa faixa.
- Próximos passos: ajuste de hiperparâmetros (ex.: Optuna) e previsão de *qual* modo de falha vai ocorrer (multiclasse).

## Ferramentas

Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, seaborn, Plotly, Streamlit, Jupyter.

## Referência

Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications*. Third International Conference on Artificial Intelligence for Industries (AI4I). Dataset disponível no [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), licença CC BY 4.0.

---

## English summary

**Predictive maintenance with sensor data.** An XGBoost model estimates each machine's probability of failure from five sensor readings (air and process temperature, rotational speed, torque, tool wear) so the maintenance team can prioritize inspections.

- **Data:** AI4I 2020 (UCI), 10,000 records, 3.4% failures. Failure-mode columns were dropped to avoid data leakage.
- **Key result (held-out test set):** catches **87%** of failures while flagging only 4.2% of machines; PR-AUC 0.894. Under a 10:1 cost assumption (missed failure vs. unnecessary inspection), total cost drops by 83%.
- **Biggest gain:** physics-based features (mechanical power, temperature difference, wear × torque) raised cross-validated PR-AUC from 0.78 to 0.86.
- **Calibrated probabilities:** class weighting (`scale_pos_weight`) inflated the predicted risk; removing it made predicted probabilities match observed failure rates without hurting detection.
- **PCA did not help:** with only 8 informative inputs, reducing to 5 or fewer components hurt performance, and it only matched the no-PCA baseline at 7 components, barely a reduction.
- **Decision threshold** (0.11) chosen by minimizing business cost on out-of-fold predictions, close to the theoretical 1/(1+10) for calibrated probabilities.
- Full scikit-learn pipeline saved with `joblib`; `src/predict.py` scores new raw sensor readings.
- **[Interactive Streamlit app](https://manutencao-preditiva-guilherme-dalbem.streamlit.app/)** (PT/EN): adjust sensor readings, see the failure probability and a SHAP explanation of each prediction, or score a CSV of machines.
