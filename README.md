# Physarum Memory (`physarum-memory`)

A fast, zero-dependency local associative memory & search engine written in pure Python standard library (**0% GPU, 0 external packages**).

Designed for personal note vaults, mathematical/code workspaces (Lean 4, Rust, Python, LaTeX, Markdown, JSON/YAML/TOML, `.docx`), and local AI agent memory (roughly **100 to 20,000 chunks**) where you want fast typo-tolerant recall and 1-hop associative context without running a vector database or downloading embedding models.

---

## Architecture (v3)

Underneath the *Physarum polycephalum* (slime-mold trail) inspiration, v3 combines classic Information Retrieval primitives with code- & math-aware indexing:

1. **Code- & Math-Aware Tokenization** — preserves full compound identifiers (`kelvinMandelLift6_dipRotation3`, `skew_triad_swap_neg`, `PathionQ88`) while also indexing their `snake_case`, `camelCase`, and numeric-stem sub-tokens so natural-language queries hit symbols directly via BM25.
2. **BM25 Lexical Scoring** — exact & multi-term relevance with document-length normalization and title boosting.
3. **Length-Normalized, IDF-Weighted Character Trigrams** — inverted index over full-chunk 3-character slices where rare trigrams carry higher weight, unseen query trigrams receive full max-IDF penalty, and gentle length normalization stops huge chunks from drowning out concise hits.
4. **Length-Bucketed Bounded Damerau-Levenshtein (`3..5` chars)** — recovers single edits *and* adjacent transpositions (`sqk`→`sql`, `jtw`→`jwt`, `ssg`→`ssh`) in short acronyms where pure trigrams break down, while skipping noisy 2-char fuzzy expansion.
5. **Syntax-Filtered, PMI-Weighted, Degree-Capped 1-Hop Associative Graph** — excludes language/proof boilerplate (`theorem`, `simp`, `ring`, `pub`, `fn`, `mut`, pure digits) and high-DF super-hubs from graph edges (while keeping them searchable in BM25), tracks true rarest shared concepts, and caps node degree (`max_degree=8`).
6. **Multi-Anchor, Cross-File-Aware Bridging + Persistent Damped Trails** — expands 1-hop bridges across top direct anchors, prefers cross-file jumps (e.g. Lean 4 theorem ↔ Rust test/kernel), and merges dynamic `reinforce_trail` edges so even **lexically disjoint** documents can be bridged and persisted across sessions via gzipped JSON caches (`.json.gz`).
7. **Structure-Aware Chunkers & Pruned Directory Walks** — automatically skips `.git`, `.lake`, `target`, `node_modules`, `.venv`, lockfiles, and compacts numeric-heavy JSON data dumps; attaches `/--` & `///` docstrings to Lean 4 and Rust declarations with exact file line ranges.

---

## Benchmarks & Tests

### Unit & Regression Tests
```bash
python -m unittest discover -s tests -v
```

### Reproducible 64-Query Blind Benchmark (`--strict` adds isolated acronym & disjoint trail checks)
Run `python benchmark.py --strict` to reproduce on your machine (200-document corpus with deliberate super-hub noise injected into every document):

| Category | Exact Grep | Physarum v1 (Raw) | **Physarum v3** |
| :--- | :---: | :---: | :---: |
| `exact` (multi-term) | 6/10 (60%) | 10/10 (100%) | **10/10 (100%)** |
| `typo` (heavy multi-char) | 0/12 (0%) | 12/12 (100%) | **12/12 (100%)** |
| `short_typo` (3–4 char acronyms) | 0/10 (0%) | 10/10 (100%) | **10/10 (100%)** |
| `partial_id` (compound IDs) | 6/10 (60%) | 10/10 (100%) | **10/10 (100%)** |
| `bridge_1hop` (indirect links) | 0/8 (0%) | 4/8 (50%) | **8/8 (100%)** |
| `fp_trap` (nonsense traps) | 14/14 (100%) | 14/14 (100%) | **14/14 (100%)** |
| **TOTAL SCORE** | **26/64 (41%)** | **60/64 (94%)** | **64/64 (100%)** |
| **STRICT: Isolated 3-char acronyms** | — | — | **9/9 (100%)** |
| **STRICT: Disjoint trail bridge** | — | — | **PASS** |

---

## Quick Start

### CLI
```bash
# Search a mixed Lean 4 / Rust / Markdown workspace with persistent caching
python physarum.py ./your_project "kelvin mandel lift" --top 5 --cache .physarum.json.gz

# Inspect index & graph stats
python physarum.py ./your_project --stats --cache .physarum.json.gz

# Filter extensions or emit JSON
python physarum.py ./your_project "cayly dicson pathon" --ext .lean,.rs,.md --json

# Reinforce a persistent associative trail between two chunks (even lexically disjoint ones)
python physarum.py ./your_project --reinforce "src/Spec.lean#L10-24" "src/kernel.rs#L1-18" --cache .physarum.json.gz
```

### Python API
```python
from physarum import Document, PhysarumIndex, load_or_build_folder

idx = PhysarumIndex()
idx.build([
    Document("1", "slime_mold.md", "Physarum maps optimal nutrient trails across Tokyo."),
    Document("2", "trails.md", "Reinforced nutrient trails bridge distant memories in 1 hop."),
])

for hit in idx.search("toky rail", top_k=3):
    print(hit.match_type, hit.score, hit.doc_id, hit.reason)

# Damped usage reinforcement (works even for lexically disjoint docs)
idx.reinforce_trail("1", "2")

# Save & reload compressed cache
idx.save("memory_cache.json.gz")
idx2, manifest = PhysarumIndex.load("memory_cache.json.gz")
```

---

## Honest Limits (Where Embeddings Still Win)

- **Zero-lexical-overlap synonyms:** If you search `"car"` and a file only says `"automobile"` — and no third file ever bridges those terms and no trail has been reinforced — neither trigrams nor co-occurrence can link them. Use neural embeddings if you need pure cross-synonym semantic search on large corpora.
- **Scale:** Designed for fast in-memory local vaults (~100–20,000 chunks). For multi-million-document search, use SQLite FTS5, Tantivy, or a dedicated search engine.
