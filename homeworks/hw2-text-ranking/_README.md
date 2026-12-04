
# HW3 — VK MARCO Learning to Rank

- Kaggle nick: **Snomty**
- Kaggle команда (в лидерборде результат под ней): **Minakov Danil**
- Public LB: **0.62372**

## Модель

CatBoostRanker с функцией потерь YetiRank.
Признаки: 67 исходных + 67 z-score внутри запроса (нормировка по QueryId) = 134.

## Лучшие гиперпараметры

- iterations: 1000
- learning_rate: 0.05
- depth: 6
- l2_leaf_reg: 3.0
- loss_function: YetiRank
- eval_metric: NDCG:top=10
- early_stopping_rounds: 100
- use_best_model: True
- random_seed: 42

## Время работы

~4–5 минут, пик памяти ~2–3 ГБ.
