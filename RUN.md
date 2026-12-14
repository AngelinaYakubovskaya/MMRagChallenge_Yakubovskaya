# Инструкция по запуску решения MM-RAG

## Состав решения

| Файл | Назначение |
|---|---|
| `solution.py` | построение индекса (`index`) и поиск (`search`) с абляциями |
| `requirements-solution.txt` | зависимости решения |
| `runs/index/` | построенный индекс (`dense.npy`, `pages.jsonl`, `stats.json`) |
| `runs/test.jsonl` | итоговые предсказания по test (100 вопросов) |
| `runs/dev.jsonl` | предсказания по dev (для проверки метрик) |
| `runs/*_stats.json` | время поиска, P95, пиковая память, размер индекса |
| `REPORT.md` | экспериментальный отчёт |
| `experiments/` | скрипты отрицательных и промежуточных экспериментов (в работе решения не участвуют) |

## Окружение

Проверено на Python 3.11.9, Windows 11, CPU (16 логических ядер, 13.9 ГБ RAM), без GPU.
На CPU решение работает, на NVIDIA T4 16 ГБ автоматически используется CUDA
(`torch.cuda.is_available()`).

```bash
python -m pip install -r requirements-solution.txt
```

При первом запуске `transformers` скачает веса моделей с Hugging Face
(нужен доступ в интернет; после скачивания можно выставить `HF_HUB_OFFLINE=1`):

* `BAAI/bge-large-en-v1.5`, ревизия `d4aa6901d3a41ba39fb536a557fa166f842b0e09` (~1,3 ГБ);
* `BAAI/bge-reranker-large` (~2,2 ГБ).

Внешние inference API не используются, все модели запускаются локально.

## 1. Построение индекса

```bash
python solution.py index --batch-size 32
```

Читает `data/pages.jsonl` (927 страниц), кодирует OCR-текст каждой страницы
BGE-энкодером (`max_length=512`, CLS, L2-нормировка), сохраняет в `runs/index/`:
`dense.npy` (927x1024 float32), `pages.jsonl` (doc_id, page_id, текст), `stats.json`.
BM25 строится в памяти при старте поиска (~0.2 с вместе с чтением `pages.jsonl`), на диск
не сохраняется. Батч индексации 32, точность float32.

## 2. Поиск

```bash
python solution.py search --split dev    # -> runs/dev.jsonl (+ runs/dev_stats.json)
python solution.py search --split test   # -> runs/test.jsonl (+ runs/test_stats.json)
```

По умолчанию включена итоговая конфигурация: dense (BGE) + BM25, RRF (k=60),
бонус +5,0 страницам, явно упомянутым в вопросе, cross-encoder reranking top-20
кандидатов (`BAAI/bge-reranker-large`, `max_length=512`), итог
`RRF(first) + 0,3 * RRF(CE)`, выдача top-5 уникальных `page_id`.

## 3. Оценка на dev

```bash
python evaluate.py runs/dev.jsonl
```

## Абляции для отчёта

```bash
python solution.py search --split dev --no-bm25 --no-rerank --ref-boost 0 --output runs/dev_baseline.jsonl
python solution.py search --split dev --no-rerank --ref-boost 0 --output runs/dev_hybrid.jsonl
python solution.py search --split dev --no-rerank --output runs/dev_ref.jsonl
python solution.py search --split dev --output runs/dev.jsonl
```

На Windows для вывода кириллицы/UTF-8 при необходимости: `PYTHONIOENCODING=utf-8`.
