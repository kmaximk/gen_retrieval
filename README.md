# Generative Retrieval

## Exact и ANN на готовых векторах

Пакет сравнивает точный поиск FAISS `IndexFlatIP` и приближённый HNSW
на одних и тех же L2-нормализованных векторах. Оба варианта работают на CPU.

Для запуска нужен Python 3.12+ и полный комплект векторов выбранной модели:
`corpus.npy`, `queries.npy`, `corpus_ids.json`, `queries_ids.json`, `manifest.json`.
В `manifest.json` нужны статус `complete`, описание encoder и секция `artifacts`
с размерностями, именами и SHA-256 файлов матриц и ID. Строки матриц должны
соответствовать порядку ID. Готовый комплект для зафиксированного прогона
передаётся отдельно от репозитория.

Из корня проекта установи зависимости и скачай разметку полного LIMIT:

```bash
python -m pip install -e '.[retrieval]'
mkdir -p data/limit
curl -fL 'https://raw.githubusercontent.com/google-deepmind/limit/90c5dd3a7c3c0d68bc6cc7a0c5b0f4ca124dfdcb/data/limit/qrels.jsonl' -o data/limit/qrels.jsonl
printf '%s  %s\n' 'a4f9b25b694623c240c6499fb8d8a4896355db9c840f29bd14580d0d4100ea89' data/limit/qrels.jsonl | sha256sum -c -
```

Для Gemma распакуй комплект в `data/embeddings/limit-embeddinggemma2`,
для Qwen — в `data/embeddings/limit-qwen3-8b-openrouter`. Запусти нужный конфиг:

```bash
python -m gen_retrieval.retrieval --config configs/retrieval.toml
python -m gen_retrieval.retrieval --config configs/retrieval_qwen.toml
```

Каждая команда сохраняет `exact_run.json`, `hnsw_run.json`, `metrics.json`
и, при `save_indexes = true`, индексы FAISS в каталог `output` из конфига.
Для повторного запуска укажи новый пустой `output`. Для маленькой выборки
уменьши `top_k` и `cutoffs` с учётом размера корпуса.

В отчёте `R@k` — Recall по qrels, `overlap@k` — доля общих документов
в выдачах HNSW и exact. При многопоточном построении HNSW возможны небольшие
различия в графе. Для повторяемого построения можно поставить `threads = 1`.

```bash
python -m unittest discover -s tests -p test_retrieval.py -v
```
