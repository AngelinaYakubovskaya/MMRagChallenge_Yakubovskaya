# Инструкция по запуску решения MM-RAG

## Состав репозитория

| Файл | Назначение |
|---|---|
| `solution.py` | исходный код решения: построение индекса (`index`) и поиск (`search`) |
| `challenge.py` | вспомогательные функции чтения/записи JSONL (из задания) |
| `evaluate.py` | подсчёт метрик на dev (из задания) |
| `requirements-solution.txt` | зависимости решения |
| `REPORT.md` | экспериментальный отчёт |
| `AI_AGENT_PROMPTS.md` | набор промптов и описание работы ИИ-агента |
| `runs/test.jsonl` | итоговые предсказания на test (100 вопросов) |
| `runs/dev*.jsonl` | предсказания на dev для всех конфигураций из отчёта |
| `runs/*_stats.json` | время поиска, P95, память, размер индекса |

В репозиторий **не входят**:
- папка `data/` (927 страниц, вопросы dev/test, изображения) - это данные задания
  (из репозитория задания https://github.com/spbuiinod2026/MMRagChallenge),
  должны лежать рядом с `solution.py` (пути в коде: `data/pages.jsonl`,
  `data/dev.jsonl`, `data/test.jsonl`);
- `runs/index/` — построенный индекс; он **создаётся командой `index`** (см. ниже)
  и в репозиторий не добавлен из-за размера.

## Окружение и зависимости

Проверено на Python 3.11.9, Windows 11, CPU (16 логических ядер, 13,9 ГБ RAM), без GPU.
На CPU решение работает, на NVIDIA T4 16 ГБ автоматически используется CUDA
(`torch.cuda.is_available()`).

При первом запуске `transformers` скачивает веса моделей с Hugging Face (после скачивания можно выставить `HF_HUB_OFFLINE=1`):

* `BAAI/bge-large-en-v1.5`, ревизия `d4aa6901d3a41ba39fb536a557fa166f842b0e09` (~1,3 ГБ);
* `BAAI/bge-reranker-large` (~2,2 ГБ).

Внешние inference API не используются, все модели запускаются локально.

## Воспроизведение с нуля

1. Данные курса (папка `data/`) рядом с кодом:

2. Установите зависимости:

```bash
python -m pip install -r requirements-solution.txt
```

3. Постройте индекс:

```bash
python solution.py index --batch-size 32
```

Читает `data/pages.jsonl` (927 страниц), кодирует OCR-текст каждой страницы
BGE-энкодером (`max_length=512`, CLS, L2-нормировка), сохраняет в `runs/index/`:
`dense.npy` (927x1024 float32), `pages.jsonl` (doc_id, page_id, текст), `stats.json`.
BM25 строится в памяти при старте поиска (~0,2 с вместе с чтением `pages.jsonl`), на диск
не сохраняется. Батч индексации 32, точность float32. Время на CPU ≈ 762с.

4. Воспроизведите предсказания и метрики на dev:

```bash
python solution.py search --split dev     # -> runs/dev.jsonl, runs/dev_stats.json
python evaluate.py runs/dev.jsonl
```

Ожидаемый результат на dev: Recall@5 0,8775, nDCG@5 0,7593, MRR@5 0,7538,
AllEvidence@5 0,825.

5. Получите предсказания на test:

```bash
python solution.py search --split test    # -> runs/test.jsonl, runs/test_stats.json
```

Результат детерминирован (seed не используется) и совпадает с `runs/test.jsonl`
из репозитория. Время на CPU ≈ 2103с (~35мин), на NVIDIA T4 быстрее.

## Параметры итоговой конфигурации

Dense (BGE) + BM25, слияние RRF (k=60); бонус +5,0 страницам, явно упомянутым в вопросе
(«first page», «page 15» и т.п.); переранжирование top-20 кандидатов cross-encoder'ом
`BAAI/bge-reranker-large` (`max_length=512`); итог `RRF(first) + 0,3 * RRF(CE)`;
выдача top-5 уникальных `page_id`.

## Абляции для отчёта

```bash
python solution.py search --split dev --no-bm25 --no-rerank --ref-boost 0 --output runs/dev_baseline.jsonl
python solution.py search --split dev --no-dense --no-rerank --ref-boost 0 --output runs/dev_bm25.jsonl
python solution.py search --split dev --no-rerank --ref-boost 0 --output runs/dev_hybrid.jsonl
python solution.py search --split dev --no-rerank --output runs/dev_ref.jsonl
python solution.py search --split dev --output runs/dev.jsonl
```

На Windows для вывода кириллицы/UTF-8 при необходимости: `PYTHONIOENCODING=utf-8`.
