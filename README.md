# Generative Retrieval

Репозиторий содержит BM25-бейзлайны для LIMIT и MS MARCO Passage Ranking v1.
Для запуска Python-кода нужен Python 3.12 или новее.

## Структура

```text
experiments/
├── limit/            проверка компактного индекса по зафиксированной версии BM25
└── msmarco/          BM25 на CPU и CUDA, референс Anserini и оценка TREC

src/gen_retrieval/data/limit/   корпус, запросы и qrels LIMIT
```

## LIMIT

Команда использует данные из репозитория и сравнивает top-100 компактного
индекса с результатами BM25 из коммита, закреплённого в эксперименте.
Нужны Git с историей этого коммита и NumPy.

```bash
python -m experiments.msmarco.benchmark limit --limit-dir src/gen_retrieval/data/limit
```

Отчёт по умолчанию сохраняется в `.cache/msmarco/runs/limit-project.json`.

## MS MARCO

Локальной реализации нужны PyTorch и зависимости из
`experiments/msmarco/requirements.txt`. Запускайте команды из корня репозитория.

```bash
bash experiments/msmarco/fetch.sh project
python -m experiments.msmarco.benchmark msmarco --device cpu
```

`fetch.sh` сохраняет корпус, запросы и разметку в `.cache/msmarco`.
Результаты ранжирования и отчёт с метриками сохраняются в `.cache/msmarco/runs`.
Для референса Anserini используется `reference.sh`, для запуска на Boyle — `boyle.sbatch`.
