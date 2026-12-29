# МОБОД 2026 · ДЗ3 · GraphConv

Булат Карамов, Kaggle `bulatkaramov`.

**38-е место в итоговом Private Leaderboard, ROC AUC 0,77913, 3 балла по критериям задания.** Публичный ROC AUC того же сабмита — **0,78415**. [Рейтинг Kaggle](https://www.kaggle.com/competitions/mipt-gnn-2026/leaderboard) · [Условие и критерии](https://code.mipt.ru/courses-public/mobod/public/-/blob/gnn_2026/Readme.md)

| Модель | Локальный ROC AUC |
|---|---:|
| Локальная реализация бейзлайна GraphConv | 0,76624 |
| GraphConv с поправкой по внутренним фолдам | 0,78845 |
| Отправленный GraphConv со статистиками окрестности | **0,79025** |

Все оценки в таблице рассчитаны по одним и тем же 2 039 парам «вершина × метка». Разбиение 80/20 сделано по вершинам с seed 402. ROC AUC считается по всем парам совместно. Это разбиение использовалось для выбора настроек и эпох.

Два слоя GraphConv агрегируют входящих соседей через mean, max и sum. Входные преобразования раздельные для двух типов вершин, веса сообщений обучаются по признакам рёбер, выходные головы раздельные для четырёх меток. Пропущенные метки исключаются из функции потерь. При обучении используется маскирование входных признаков и экспоненциальное усреднение весов.

Поправка к логитам обучается на прогнозах из четырёх внутренних фолдов и использует ошибки на соседних размеченных вершинах, степени вершин и PCA-сводки признаков соседей и рёбер. PCA обучается на обучающих вершинах. Вес попарной потери — 0,75, температура — 1,5. На тесте используется один чекпойнт GraphConv с этой поправкой.

## Воспроизведение

Запускайте команды из корня репозитория на Python 3.12. Поместите `df_nodes.parquet`, `df_edges.parquet`, `train.csv`, `test.csv` и `sample_submission.csv` из раздела Data в `data/`. Можно указать другой путь через `--data`. [Данные Kaggle](https://www.kaggle.com/competitions/mipt-gnn-2026/data)

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
.venv/bin/python train.py --data data --model graphconv --device cpu \
  --epochs 11 --threads 3 --split-seed 402 --patience 4 \
  --learning-rate 0.0038 --dropout 0.36 --learn-edge-weights --shared-aggregation \
  --shuffle-train --feature-dropout 0.20 --ema-decay 0.95 --graph-residual-head \
  --output runs/rebuild/base

OPENBLAS_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 OMP_NUM_THREADS=3 \
.venv/bin/python oof_calibration.py --data data --final \
  --checkpoint runs/rebuild/base/graphconv --output runs/rebuild/result
```

`--final` фиксирует отправленную конфигурацию поправки. Скрипт сохраняет `metrics.json`, `validation.csv` и `submission.csv` с 5 018 прогнозами в порядке шаблона Kaggle. Контрольное обучение с нуля на CPU Apple M5 дало ROC AUC 0,78976 на тех же парах.

После запуска итоговые файлы находятся в `runs/rebuild/result/`.

В репозитории есть код обучения и расчёта прогнозов. Исходные данные выдаются участникам на Kaggle.
