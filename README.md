# MM-RAG Challenge — Yakubovskaya

Решение задачи поиска релевантных страниц документа (MM-RAG Challenge).

## Метод
Двухэтапный поиск внутри документа:
1. BGE `BAAI/bge-large-en-v1.5` по OCR-тексту страниц + BM25, слияние RRF (k=60); бонус страницам, явно указанным в вопросе («first page», «page 15» и т.п.).
2. Переранжирование top-20 кандидатов cross-encoder'ом `BAAI/bge-reranker-large`; итог `RRF(first) + 0,3 * RRF(CE)`.

## Результаты на dev
- Recall@5: **0,8775** (baseline 0,7383)
- nDCG@5: 0,7593, MRR@5: 0,7538, AllEvidence@5: 0,825

## Файлы
- `solution.py` — построение индекса (`index`) и поиск (`search`)
- `RUN.md` — инструкция по запуску
- `requirements-solution.txt` — зависимости
- `REPORT.md` — экспериментальный отчёт
- `runs/test.jsonl` — итоговые предсказания на test (100 вопросов)
- `runs/dev*.jsonl`, `runs/*_stats.json` — предсказания и метрики на dev
- `challenge.py`, `evaluate.py` — вспомогательные файлы комплекта курса

## Запуск
```bash
python -m pip install -r requirements-solution.txt
python solution.py index --batch-size 32
python solution.py search --split test
