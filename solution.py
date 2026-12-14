"""MM-RAG Challenge — гибридный поиск страниц (BGE + BM25 + page-ref + cross-encoder).

Итоговая архитектура (двухэтапный поиск в пределах документа):
  1. Индекс: каждая страница (OCR-текст) кодируется BAAI/bge-large-en-v1.5
     (CLS-токен, L2-нормировка, max_length=512). BM25 строится в памяти по тому же тексту.
  2. Первый этап: для страниц документа считаются dense- и BM25-оценки и сливаются
     Reciprocal Rank Fusion (RRF, k=60). Страницы, явно упомянутые в вопросе
     ("first page", "last N pages", "page K", "cover/title page"), получают бонус +5.0.
  3. Второй этап: top-20 кандидатов первого этапа переранжируются cross-encoder'ом
     BAAI/bge-reranker-large. Итоговая оценка = RRF(first_stage) + 0.3 * RRF(CE).
  4. Возвращаются top-5 уникальных page_id (0-based) в порядке релевантности.

Команды:
  python solution.py index                 # построить индекс из data/pages.jsonl
  python solution.py search --split dev    # предсказания по data/dev.jsonl
  python solution.py search --split test   # предсказания по data/test.jsonl

Абляции для отчёта:
  --no-bm25 --no-rerank --ref-boost 0   baseline (только dense BGE)
  --no-rerank --ref-boost 0             dense + BM25 RRF
  --no-rerank                           dense + BM25 RRF + page-ref boost
  (по умолчанию)                        полная система с cross-encoder
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import re
import time
from pathlib import Path

import numpy as np

from challenge import read_jsonl, write_jsonl

DENSE_MODEL = "BAAI/bge-large-en-v1.5"
DENSE_REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = "BAAI/bge-reranker-large"
EMBED_DIM = 1024
TOKEN_RE = re.compile(r"[a-z0-9]+")


# --------------------------------------------------------------------------- #
# Ресурсы процесса
# --------------------------------------------------------------------------- #
def peak_rss_mib() -> float:
    """Пиковый RSS процесса в МиБ (Windows psapi или POSIX getrusage)."""
    try:
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / 2**20
    except Exception:
        pass
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return 0.0


# --------------------------------------------------------------------------- #
# Модели
# --------------------------------------------------------------------------- #
class DenseEncoder:
    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(DENSE_MODEL, revision=DENSE_REVISION)
        self.model = AutoModel.from_pretrained(DENSE_MODEL, revision=DENSE_REVISION)
        self.model.eval().to(self.device)

    def encode_pages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Кодирует тексты страниц; сортировка по длине уменьшает padding."""
        torch = self.torch
        vectors = np.empty((len(texts), EMBED_DIM), dtype=np.float32)
        if not texts:
            return vectors
        lengths = [len(self.tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]
        order = np.argsort(lengths)
        start = time.perf_counter()
        with torch.inference_mode():
            for pos in range(0, len(texts), batch_size):
                idx = order[pos : pos + batch_size]
                batch = self.tokenizer(
                    [texts[int(i)] for i in idx],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**batch).last_hidden_state[:, 0]
                emb = torch.nn.functional.normalize(hidden, dim=1).float().cpu().numpy()
                vectors[idx] = emb
                done = min(pos + batch_size, len(texts))
                if pos % (batch_size * 10) == 0 or done == len(texts):
                    print(
                        f"  encode {done}/{len(texts)} pages, {time.perf_counter() - start:.1f} s",
                        flush=True,
                    )
        return vectors

    def encode_query(self, question: str) -> np.ndarray:
        torch = self.torch
        batch = self.tokenizer(
            [QUERY_PREFIX + question],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(hidden, dim=1).float().cpu().numpy()[0]

    def peak_vram_mib(self) -> float:
        if self.device == "cuda":
            return self.torch.cuda.max_memory_allocated() / 2**20
        return 0.0


class Reranker:
    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL)
        self.model.eval().to(self.device)

    def score(self, question: str, passages: list[str], batch_size: int = 32) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        torch = self.torch
        scores = []
        with torch.inference_mode():
            for pos in range(0, len(passages), batch_size):
                batch = self.tokenizer(
                    [question] * len(passages[pos : pos + batch_size]),
                    passages[pos : pos + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**batch).logits.view(-1)
                scores.append(logits.float().cpu().numpy())
        return np.concatenate(scores)

    def peak_vram_mib(self) -> float:
        if self.device == "cuda":
            return self.torch.cuda.max_memory_allocated() / 2**20
        return 0.0


# --------------------------------------------------------------------------- #
# Индекс
# --------------------------------------------------------------------------- #
def build_index(index_dir: Path, batch_size: int = 32) -> dict:
    import rank_bm25  # noqa: F401  (проверка зависимости при индексации)

    start = time.perf_counter()
    encoder = DenseEncoder()
    rows = list(read_jsonl("data/pages.jsonl"))
    rows.sort(key=lambda r: (r["doc_id"], r["page_id"]))
    texts = [r["ocr_text"] or "" for r in rows]

    vectors = encoder.encode_pages(texts, batch_size=batch_size)
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "dense.npy", vectors)
    with (index_dir / "pages.jsonl").open("w", encoding="utf-8") as f:
        for row, text in zip(rows, texts):
            print(
                json.dumps(
                    {"doc_id": row["doc_id"], "page_id": row["page_id"], "text": text},
                    ensure_ascii=False,
                ),
                file=f,
            )

    stats = {
        "pages": len(rows),
        "dense_model": DENSE_MODEL,
        "dense_revision": DENSE_REVISION,
        "embed_dim": EMBED_DIM,
        "index_bytes": sum(p.stat().st_size for p in index_dir.iterdir() if p.is_file()),
        "dense_bytes": (index_dir / "dense.npy").stat().st_size,
        "pages_bytes": (index_dir / "pages.jsonl").stat().st_size,
        "index_seconds": round(time.perf_counter() - start, 2),
        "device": encoder.device,
        "peak_vram_mib": round(encoder.peak_vram_mib(), 1),
        "peak_rss_mib": round(peak_rss_mib(), 1),
    }
    with (index_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


# --------------------------------------------------------------------------- #
# Поиск
# --------------------------------------------------------------------------- #
def tokenize_for_bm25(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def rrf_rank(scores: np.ndarray, k: int = 60) -> np.ndarray:
    """RRF-вклад по убыванию score. Возвращает массив в исходном порядке индексов."""
    order = np.lexsort((np.arange(len(scores)), -scores))  # при равенстве — меньший page
    contribution = np.zeros(len(scores), dtype=np.float64)
    for rank, idx in enumerate(order, 1):
        contribution[idx] = 1.0 / (k + rank)
    return contribution


def parse_page_refs(question: str, max_page: int) -> set[int]:
    """Явные ссылки на страницы в вопросе (1-based номер -> 0-based page_id)."""
    q = question.lower()
    boost: set[int] = set()
    m = re.search(r"\bfirst\s+(\d+)?\s*pages?\b", q)
    if m:
        n = int(m.group(1)) if m.group(1) else 1
        boost |= set(range(max(1, min(n, max_page + 1))))
    m = re.search(r"\blast\s+(\d+)?\s*pages?\b", q)
    if m:
        n = int(m.group(1)) if m.group(1) else 1
        n = max(1, min(n, max_page + 1))
        boost |= set(range(max_page - n + 1, max_page + 1))
    for m in re.finditer(r"\bpage\s+(\d+)\b", q):
        k = int(m.group(1))
        if 1 <= k <= max_page + 1:
            boost.add(k - 1)
    if re.search(r"\bcover\s+page\b|\btitle\s+page\b", q):
        boost.add(0)
    return boost


def search(
    index_dir: Path,
    questions_path: Path,
    output_path: Path,
    use_dense: bool = True,
    use_bm25: bool = True,
    rerank: bool = True,
    rrf_k: int = 60,
    ref_boost: float = 5.0,
    top_candidates: int = 20,
    ce_weight: float = 0.3,
    batch_size: int = 32,
) -> dict:
    import rank_bm25

    if not use_dense and not use_bm25:
        raise ValueError("Нужен хотя бы один канал первого этапа: --no-dense и --no-bm25 одновременно нельзя")

    load_start = time.perf_counter()
    pages = list(read_jsonl(index_dir / "pages.jsonl"))
    vectors = np.load(index_dir / "dense.npy")
    if vectors.shape != (len(pages), EMBED_DIM):
        raise ValueError(f"Индекс не согласован: vectors {vectors.shape} vs pages {len(pages)}")

    tokenized = [tokenize_for_bm25(p["text"]) for p in pages]
    bm25 = rank_bm25.BM25Okapi(tokenized) if use_bm25 else None

    doc_pages: dict[str, list[int]] = {}
    max_page_by_doc: dict[str, int] = {}
    for i, p in enumerate(pages):
        doc_pages.setdefault(p["doc_id"], []).append(i)
        max_page_by_doc[p["doc_id"]] = max(max_page_by_doc.get(p["doc_id"], -1), p["page_id"])

    encoder = DenseEncoder() if use_dense else None
    reranker = Reranker() if rerank else None
    load_seconds = time.perf_counter() - load_start

    predictions, latencies = [], []
    n_pairs = 0
    for q in read_jsonl(questions_path):
        t0 = time.perf_counter()
        doc_idx = doc_pages.get(q["doc_id"])
        if doc_idx is None:
            raise ValueError(f"Документ отсутствует в индексе: {q['doc_id']}")
        doc_idx = np.asarray(doc_idx, dtype=np.int64)
        page_ids = np.array([pages[i]["page_id"] for i in doc_idx], dtype=np.int64)

        dense_scores = np.zeros(len(doc_idx), dtype=np.float64)
        if use_dense:
            query = encoder.encode_query(q["question"])
            dense_scores = vectors[doc_idx] @ query

        bm25_scores = np.zeros(len(doc_idx), dtype=np.float64)
        if use_bm25:
            bm25_scores = np.asarray(bm25.get_scores(tokenize_for_bm25(q["question"])))[doc_idx]

        if use_dense and use_bm25:
            first = rrf_rank(dense_scores, rrf_k) + rrf_rank(bm25_scores, rrf_k)
        elif use_dense:
            first = dense_scores.astype(np.float64)
        else:
            first = bm25_scores.astype(np.float64)

        if ref_boost > 0:
            refs = parse_page_refs(q["question"], max_page_by_doc[q["doc_id"]])
            if refs:
                first = first + ref_boost * np.isin(page_ids, list(refs))

        final = first
        if rerank:
            n_cand = min(top_candidates, len(doc_idx)) if top_candidates > 0 else len(doc_idx)
            cand_local = np.lexsort((page_ids, -first))[:n_cand]
            passages = [pages[int(doc_idx[j])]["text"] for j in cand_local]
            n_pairs += len(passages)
            ce_scores = reranker.score(q["question"], passages, batch_size=batch_size)
            page_ce = np.full(len(doc_idx), -1e9, dtype=np.float64)
            page_ce[cand_local] = ce_scores
            if ce_weight > 0:
                final = rrf_rank(first, rrf_k) + ce_weight * rrf_rank(page_ce, rrf_k)
            else:
                final = rrf_rank(first, rrf_k)

        order = np.lexsort((page_ids, -final))[:5]
        best_ids = [int(page_ids[i]) for i in order]
        predictions.append({"question_id": q["question_id"], "page_ids": best_ids})
        latencies.append(1000 * (time.perf_counter() - t0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, predictions)

    index_stats = {}
    index_stats_path = index_dir / "stats.json"
    if index_stats_path.exists():
        index_stats = json.loads(index_stats_path.read_text(encoding="utf-8"))

    stats = {
        "questions": len(predictions),
        "device": (encoder or reranker).device if (encoder or reranker) else "cpu",
        "config": {
            "use_dense": use_dense,
            "use_bm25": use_bm25,
            "rerank": rerank,
            "rrf_k": rrf_k,
            "ref_boost": ref_boost,
            "top_candidates": top_candidates,
            "ce_weight": ce_weight,
            "rerank_model": RERANK_MODEL if rerank else None,
        },
        "load_seconds": round(load_seconds, 2),
        "search_ms_total": round(float(sum(latencies)), 1),
        "search_ms_mean": round(float(np.mean(latencies)), 1),
        "p95_ms": round(float(sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1]), 1),
        "rerank_pairs": n_pairs,
        "peak_vram_mib": round(
            max(encoder.peak_vram_mib() if encoder else 0.0, reranker.peak_vram_mib() if reranker else 0.0), 1
        ),
        "peak_rss_mib": round(peak_rss_mib(), 1),
        "index_bytes": index_stats.get("index_bytes", 0),
        "index_seconds": index_stats.get("index_seconds", 0),
    }
    stats_path = output_path.with_name(output_path.stem + "_stats.json")
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["index", "search"])
    parser.add_argument("--index", type=Path, default=Path("runs/index"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-dense", action="store_true")
    parser.add_argument("--no-bm25", action="store_true")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--ref-boost", type=float, default=5.0)
    parser.add_argument("--top-candidates", type=int, default=20)
    parser.add_argument("--ce-weight", type=float, default=0.3)
    args = parser.parse_args()

    if args.action == "index":
        stats = build_index(args.index, args.batch_size)
    else:
        stats = search(
            args.index,
            Path(f"data/{args.split}.jsonl"),
            args.output or Path(f"runs/{args.split}.jsonl"),
            use_dense=not args.no_dense,
            use_bm25=not args.no_bm25,
            rerank=not args.no_rerank,
            rrf_k=args.rrf_k,
            ref_boost=args.ref_boost,
            top_candidates=args.top_candidates,
            ce_weight=args.ce_weight,
            batch_size=args.batch_size,
        )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
