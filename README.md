# Physarum Memory (`physarum-memory`)

A fast, zero-dependency local associative memory & search engine written in pure Python standard library (**0% GPU, 0 external packages**).

Designed for personal note vaults and local AI agent memory (roughly **100 to 20,000 files/chunks**) where you want sub-millisecond typo-tolerant recall and 1-hop associative context without running a vector database or downloading embedding models.

---

## Architecture (v2)

Underneath the *Physarum polycephalum* (slime-mold trail) inspiration, v2 combines four classic Information Retrieval techniques:

1. **BM25 Lexical Scoring** — exact & multi-term relevance with document-length normalization.
2. **IDF-Weighted Character Trigrams** — inverted index over 3-character slices where rare trigrams carry higher weight and unseen query trigrams receive full max-IDF penalty (blocks false-positive noise).
3. **Bounded Short-Token Levenshtein (`len <= 5`)** — recovers 1-character typos in short acronyms and identifiers (`SQL`, `JWT`, `API`, `DNS`, `SSH`) where character trigrams alone break down.
4. **PMI-Filtered, Degree-Capped 1-Hop Associative Graph + Damped Trails** — connects documents that share rare, high-specificity concepts while ignoring generic "super-hub" words (`config`, `notes`, `TODO`). Capped at 1 hop and `max_degree=8` to prevent small-world collapse, with optional damped usage reinforcement (`reinforce_trail`).

---

## Reproducible 64-Query Blind Benchmark

Run `python benchmark.py` to reproduce on your machine (200-document corpus with deliberate super-hub noise injected into every document):

| Category | Exact Grep | Physarum v1 (Raw) | **Physarum v2** |
| :--- | :---: | :---: | :---: |
| `exact` (multi-term) | 6/10 (60%) | 10/10 (100%) | **10/10 (100%)** |
| `typo` (heavy multi-char) | 0/12 (0%) | 12/12 (100%) | **12/12 (100%)** |
| `short_typo` (3–4 char acronyms) | 0/10 (0%) | 10/10 (100%) | **10/10 (100%)** |
| `partial_id` (compound IDs) | 6/10 (60%) | 10/10 (100%) | **10/10 (100%)** |
| `bridge_1hop` (indirect links) | 0/8 (0%) | 4/8 (50%) | **8/8 (100%)** |
| `fp_trap` (nonsense traps) | 14/14 (100%) | 14/14 (100%) | **14/14 (100%)** |
| **TOTAL SCORE** | **26/64 (41%)** | **60/64 (94%)** | **64/64 (100%)** |
| **AVG LATENCY** | `0.034 ms` | `3.648 ms` | **`0.194 ms`** |

*(v2 index build across 200 docs: ~10.7 ms; 18.8× faster per query than v1 linear scan.)*

---

## Quick Start

### CLI
```bash
python physarum.py ./your_notes "sqk vacuum" --top 5
python physarum.py ./your_notes "physrauum slim mold" --json
```

### Python API
```python
from physarum import Document, PhysarumIndex

idx = PhysarumIndex()
idx.build([
    Document("1", "slime_mold.md", "Physarum maps optimal nutrient trails across Tokyo."),
    Document("2", "trails.md", "Reinforced nutrient trails bridge distant memories in 1 hop."),
])

for hit in idx.search("toky rail", top_k=3):
    print(hit.match_type, hit.score, hit.doc_id, hit.reason)

# Optional damped usage reinforcement
idx.reinforce_trail("1", "2")
```

---

## Honest Limits (Where Embeddings Still Win)

- **Zero-lexical-overlap synonyms:** If you search `"car"` and a file only says `"automobile"` — and no third file ever bridges those terms — neither trigrams nor co-occurrence can link them. Use neural embeddings if you need pure cross-synonym semantic search on large corpora.
- **Scale:** Designed for fast in-memory local vaults (~100–20,000 chunks). For multi-million-document search, use SQLite FTS5, Tantivy, or a dedicated search engine.
