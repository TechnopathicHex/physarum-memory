#!/usr/bin/env python3
"""
physarum.py — Zero-dependency local associative memory & search engine (v3).

Architecture (Pure Python Standard Library, 0% GPU):
  1. Code- & math-aware tokenization (preserves compound identifiers + splits snake_case/camelCase)
  2. BM25 lexical scoring (exact & multi-term relevance with length normalization)
  3. IDF-weighted full-chunk character trigrams (typo-tolerant fuzzy recall)
  4. Length-bucketed bounded Levenshtein recovery for short tokens/acronyms (3..5 chars)
  5. Syntax-filtered, PMI-weighted, degree-capped 1-hop associative graph
  6. Multi-anchor, cross-file-aware bridging merged with damped persistent Physarum trails
  7. Structure-aware chunkers (.lean, .rs, .md, .py, .tex, .json, .yaml/.yml, .toml, .docx/.doc, .txt)
  8. Compressed JSON cache (.json.gz) with mtime/size staleness checks and trail persistence

CLI Usage:
  python physarum.py <folder> "<query>" [--top 5] [--json] [--cache idx.json.gz]
  python physarum.py <folder> --stats [--cache idx.json.gz]
  python physarum.py <folder> --reinforce <doc_id_a> <doc_id_b> --cache idx.json.gz
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

CACHE_VERSION = 3

IDENT_RE = re.compile(r"[A-Za-z0-9_]+")
CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
ALPHA_NUM_SPLIT_RE = re.compile(r"^([a-z]{3,})(\d+)$")

STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "into", "your", "have",
    "will", "what", "when", "where", "which", "about", "there", "their", "then",
    "than", "them", "they", "were", "been", "being", "also", "just", "only",
    "some", "more", "most", "very", "such", "each", "other", "over", "under",
    "after", "before", "between", "through", "during", "without", "within",
    "could", "would", "should", "might", "must", "can", "not", "are", "was",
    "but", "you", "all", "any", "one", "two", "use", "used", "using",
}

# Language/proof/markup syntax keywords excluded ONLY from associative graph edges
# (still fully searchable via BM25/trigrams).
GRAPH_STOPWORDS: Set[str] = {
    # Lean 4 keywords & common tactics/types
    "theorem", "lemma", "def", "abbrev", "structure", "class", "inductive",
    "instance", "namespace", "section", "end", "open", "scoped", "import",
    "variable", "universe", "where", "have", "let", "fun", "match", "simp",
    "simp_rw", "rw", "ring", "linarith", "nlinarith", "omega", "norm_num",
    "positivity", "exact", "refine", "apply", "intro", "intros", "constructor",
    "cases", "rcases", "obtain", "unfold", "calc", "rfl", "sorry", "fin",
    "nat", "int", "real", "prop", "type", "true", "false", "noncomputable",
    "private", "protected", "attribute", "example", "by", "mathlib", "finset",
    # Rust keywords & ubiquitous std/primitive tokens
    "pub", "fn", "const", "static", "mut", "ref", "impl", "trait", "struct",
    "enum", "mod", "crate", "super", "self", "return", "break", "continue",
    "loop", "while", "else", "inline", "derive", "allow", "cfg", "repr",
    "usize", "isize", "u8", "u16", "u32", "u64", "u128", "i8", "i16", "i32",
    "i64", "i128", "f32", "f64", "bool", "str", "string", "vec", "option",
    "result", "none", "ok", "err", "default", "clone", "copy", "debug",
    "assert", "assert_eq", "test", "core", "std",
    # Python & LaTeX markup boilerplate
    "async", "await", "elif", "except", "finally", "lambda", "pass", "raise",
    "yield", "dict", "list", "tuple", "set", "float", "args", "kwargs", "init",
    "mathrm", "mathbb", "mathfrak", "mathcal", "text", "frac", "sum", "begin",
    "left", "right", "textbf", "emph", "label", "cite", "eqref",
}

DEFAULT_EXTS: Tuple[str, ...] = (
    ".md", ".txt", ".rst",
    ".lean", ".rs", ".py", ".tex",
    ".json", ".yaml", ".yml", ".toml",
    ".docx", ".doc",
)

SKIP_DIRS: Set[str] = {
    ".git", ".hg", ".svn", ".lake", "lake-packages", "target", "node_modules",
    ".venv", "venv", "env", "__pycache__", "build", "dist", ".cache", "deps",
    "incremental", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".agents",
    "site-packages", "out", "obj", "bin",
}

SKIP_FILES: Set[str] = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "cargo.lock",
    "lake-manifest.json", "poetry.lock", "composer.lock",
}


def tokenize(text: str) -> List[str]:
    """
    Code- & math-aware tokenizer.
    Emits both the exact lowercased identifier (for high-IDF exact matches) and
    its camelCase / snake_case sub-tokens (for natural-language queries).
    """
    out: List[str] = []
    for raw in IDENT_RE.findall(text):
        full = raw.lower()
        if len(full) >= 2 and full not in STOPWORDS:
            out.append(full)

        # Split compound snake_case / camelCase identifiers into sub-tokens
        has_underscore = "_" in raw
        has_camel = any(c.isupper() for c in raw[1:]) if len(raw) > 1 else False
        if has_underscore or has_camel:
            emitted: Set[str] = {full}
            for seg in raw.split("_"):
                if not seg:
                    continue
                for part in CAMEL_SPLIT_RE.split(seg):
                    sub = part.lower()
                    if len(sub) >= 2 and sub not in STOPWORDS and sub not in emitted:
                        out.append(sub)
                        emitted.add(sub)
                    # Also expose alphabetic stem on tokens like `lift6` or `rotation3`
                    m = ALPHA_NUM_SPLIT_RE.match(sub)
                    if m:
                        stem = m.group(1)
                        if stem not in STOPWORDS and stem not in emitted:
                            out.append(stem)
                            emitted.add(stem)
    return out


def char_trigrams(text: str) -> Set[str]:
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return set()
    padded = f"  {cleaned}  "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def levenshtein_bounded(a: str, b: str, max_dist: int = 1) -> int:
    """
    Fast bounded Damerau-Levenshtein (OSA) distance; returns max_dist + 1 if distance
    exceeds max_dist. Treats adjacent transpositions (e.g. 'jtw' <-> 'jwt') as cost 1.
    """
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    prev2: Optional[List[int]] = None
    prev = list(range(la + 1))
    for j in range(1, lb + 1):
        curr = [j] + [0] * la
        row_min = j
        bj = b[j - 1]
        for i in range(1, la + 1):
            cost = 0 if a[i - 1] == bj else 1
            val = min(prev[i] + 1, curr[i - 1] + 1, prev[i - 1] + cost)
            if (
                prev2 is not None
                and i > 1
                and j > 1
                and a[i - 1] == b[j - 2]
                and a[i - 2] == bj
            ):
                val = min(val, prev2[i - 2] + 1)
            curr[i] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2 = prev
        prev = curr
    return prev[la]


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    meta: Dict[str, str] = field(default_factory=dict)


@dataclass
class SearchHit:
    doc_id: str
    title: str
    score: float
    match_type: str  # "DIRECT" or "BRIDGE"
    reason: str
    snippet: str
    meta: Dict[str, str] = field(default_factory=dict)


class PhysarumIndex:
    """
    In-memory zero-dependency hybrid IR + 1-hop PMI associative graph engine.
    Designed for 100 to 20,000 local documents/chunks with sub-millisecond queries.
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        max_degree: int = 8,
        min_pmi: float = 1.2,
        min_direct_score: float = 1.35,
        decay_rate: float = 0.96,
        max_term_df: int = 40,
        max_trigram_chars: int = 4000,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.max_degree = max_degree
        self.min_pmi = min_pmi
        self.min_direct_score = min_direct_score
        self.decay_rate = decay_rate
        self.max_term_df = max_term_df
        self.max_trigram_chars = max_trigram_chars

        self.docs: List[Document] = []
        self.doc_id_to_idx: Dict[str, int] = {}
        self.doc_tokens: List[Counter] = []
        self.doc_lengths: List[int] = []
        self.avg_dl: float = 1.0

        # Inverted indexes
        self.token_postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.token_idf: Dict[str, float] = {}
        self.short_vocab: Set[str] = set()  # 3..5 char tokens for Levenshtein recovery
        self.short_vocab_by_len: Dict[int, List[str]] = defaultdict(list)

        self.trigram_postings: Dict[str, Set[int]] = defaultdict(set)
        self.trigram_idf: Dict[str, float] = {}
        self.doc_tri_counts: List[int] = []
        self.avg_tri_count: float = 1.0

        # PMI-filtered, degree-capped 1-hop associative graph: doc_idx -> [(neighbor_idx, weight, shared_term)]
        self.graph: Dict[int, List[Tuple[int, float, str]]] = defaultdict(list)

        # Damped Physarum usage trails:
        #   self.trails[(u, v)] = weight (with u < v)
        #   self.trail_adj[u][v] = weight (symmetric adjacency for O(deg) lookup)
        self.trails: Dict[Tuple[int, int], float] = {}
        self.trail_adj: Dict[int, Dict[int, float]] = defaultdict(dict)

    def build(self, documents: Sequence[Document], preserve_trails: bool = False) -> None:
        # Optionally preserve existing trails keyed by stable doc_id strings
        saved_trails: List[Tuple[str, str, float]] = []
        if preserve_trails and self.trails and self.docs:
            for (u, v), w in self.trails.items():
                if u < len(self.docs) and v < len(self.docs):
                    saved_trails.append((self.docs[u].doc_id, self.docs[v].doc_id, w))

        self.docs = list(documents)
        n = len(self.docs)

        self.doc_id_to_idx = {d.doc_id: i for i, d in enumerate(self.docs)}
        self.doc_tokens = []
        self.doc_lengths = []
        self.token_postings.clear()
        self.token_idf.clear()
        self.trigram_postings.clear()
        self.trigram_idf.clear()
        self.doc_tri_counts = []
        self.short_vocab.clear()
        self.short_vocab_by_len.clear()
        self.graph.clear()
        self.trails.clear()
        self.trail_adj.clear()

        if n == 0:
            self.avg_dl = 1.0
            self.avg_tri_count = 1.0
            return

        for idx, doc in enumerate(self.docs):
            combined = f"{doc.title} {doc.title} {doc.text}"
            toks = tokenize(combined)
            counts = Counter(toks)
            self.doc_tokens.append(counts)
            self.doc_lengths.append(len(toks))

            for tok, tf in counts.items():
                self.token_postings[tok].append((idx, tf))
                if 3 <= len(tok) <= 5:
                    self.short_vocab.add(tok)

            tri_text = f"{doc.title} {doc.text[: self.max_trigram_chars]}"
            tris = char_trigrams(tri_text)
            self.doc_tri_counts.append(len(tris))
            for tri in tris:
                self.trigram_postings[tri].add(idx)

        for tok in sorted(self.short_vocab):
            self.short_vocab_by_len[len(tok)].append(tok)

        self.avg_dl = sum(self.doc_lengths) / max(1, n)
        self.avg_tri_count = sum(self.doc_tri_counts) / max(1, n)

        # Compute BM25 IDF for tokens & IDF for trigrams
        for tok, plist in self.token_postings.items():
            df = len(plist)
            self.token_idf[tok] = math.log(1.0 + (n - df + 0.5) / (df + 0.5))

        for tri, dset in self.trigram_postings.items():
            df = len(dset)
            self.trigram_idf[tri] = math.log(1.0 + (n - df + 0.5) / (df + 0.5))

        # Build syntax-filtered, PMI-weighted, degree-capped 1-hop associative graph
        # Cleanly skip high-DF super-hubs (> 20% of corpus or > max_term_df) without alphabetical slicing bias
        max_hub_df = min(self.max_term_df, max(3, int(n * 0.20)))
        pair_scores: Dict[Tuple[int, int], Tuple[float, float, str]] = {}

        for tok, plist in self.token_postings.items():
            df = len(plist)
            if (
                df < 2
                or df > max_hub_df
                or len(tok) < 3
                or tok.isdigit()
                or tok in GRAPH_STOPWORDS
            ):
                continue
            p_tok = df / n
            pmi_w = math.log2(1.0 / p_tok)
            if pmi_w < self.min_pmi:
                continue
            doc_ids = [d_idx for d_idx, _ in plist]
            for i in range(len(doc_ids)):
                u = doc_ids[i]
                for j in range(i + 1, len(doc_ids)):
                    v = doc_ids[j]
                    key = (u, v) if u < v else (v, u)
                    prev = pair_scores.get(key)
                    if prev is None:
                        pair_scores[key] = (pmi_w, pmi_w, tok)
                    else:
                        total_w, best_w, best_t = prev
                        if pmi_w > best_w:
                            best_w, best_t = pmi_w, tok
                        pair_scores[key] = (total_w + pmi_w, best_w, best_t)

        # Keep top `max_degree` strongest neighbors per node (prevents graph hairball)
        adj_tmp: Dict[int, List[Tuple[int, float, str]]] = defaultdict(list)
        for (u, v), (total_w, _, best_t) in pair_scores.items():
            if total_w >= self.min_pmi * 1.4:
                adj_tmp[u].append((v, total_w, best_t))
                adj_tmp[v].append((u, total_w, best_t))

        for u, nbrs in adj_tmp.items():
            nbrs.sort(key=lambda x: x[1], reverse=True)
            self.graph[u] = nbrs[: self.max_degree]

        # Restore preserved trails whose endpoints still exist
        for id_a, id_b, w in saved_trails:
            self._set_trail_raw(id_a, id_b, w)

    def _set_trail_raw(self, doc_id_a: str, doc_id_b: str, weight: float) -> bool:
        u = self.doc_id_to_idx.get(doc_id_a)
        v = self.doc_id_to_idx.get(doc_id_b)
        if u is None or v is None or u == v or weight < 0.02:
            return False
        key = (u, v) if u < v else (v, u)
        capped = min(2.0, weight)
        self.trails[key] = capped
        self.trail_adj[u][v] = capped
        self.trail_adj[v][u] = capped
        return True

    def reinforce_trail(self, doc_id_a: str, doc_id_b: str, amount: float = 0.35) -> bool:
        """
        Damped Physarum trail reinforcement between two co-accessed documents.
        Works for both graph-connected and lexically disjoint document pairs.
        """
        u = self.doc_id_to_idx.get(doc_id_a)
        v = self.doc_id_to_idx.get(doc_id_b)
        if u is None or v is None or u == v:
            return False
        key = (u, v) if u < v else (v, u)

        # Apply gentle global decay before reinforcing so old topics never lock out new ones
        for k in list(self.trails.keys()):
            decayed = self.trails[k] * self.decay_rate
            a, b = k
            if decayed < 0.02:
                del self.trails[k]
                self.trail_adj[a].pop(b, None)
                self.trail_adj[b].pop(a, None)
            else:
                self.trails[k] = decayed
                self.trail_adj[a][b] = decayed
                self.trail_adj[b][a] = decayed

        new_w = min(2.0, self.trails.get(key, 0.0) + amount)
        self.trails[key] = new_w
        self.trail_adj[u][v] = new_w
        self.trail_adj[v][u] = new_w
        return True

    def search(
        self,
        query: str,
        top_k: int = 5,
        enable_bridges: bool = True,
        bridge_anchors: int = 2,
        prefer_cross_file: bool = True,
    ) -> List[SearchHit]:
        if not self.docs or not query or not query.strip():
            return []

        q_clean = query.strip().lower()
        q_tokens = tokenize(q_clean)
        q_tris = char_trigrams(q_clean)

        scores: Dict[int, float] = defaultdict(float)
        reasons: Dict[int, List[str]] = defaultdict(list)

        # --- 1. Exact BM25 + Length-Bucketed Short-Token Levenshtein Recovery ---
        for qt in q_tokens:
            if qt in self.token_postings:
                idf = self.token_idf[qt]
                for idx, tf in self.token_postings[qt]:
                    dl = self.doc_lengths[idx]
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                    bm25 = idf * ((tf * (self.k1 + 1.0)) / max(1e-9, denom))
                    scores[idx] += bm25 * 1.45
                    if len(reasons[idx]) < 3:
                        reasons[idx].append(f"bm25:{qt}")
            elif 3 <= len(qt) <= 5:
                # Recover 1-edit typos in 3..5 char tokens/acronyms (e.g. 'sqk'->'sql', 'jtw'->'jwt')
                qlen = len(qt)
                for clen in (qlen - 1, qlen, qlen + 1):
                    for cand in self.short_vocab_by_len.get(clen, ()):
                        if levenshtein_bounded(qt, cand, max_dist=1) == 1:
                            idf = self.token_idf[cand]
                            for idx, tf in self.token_postings[cand]:
                                dl = self.doc_lengths[idx]
                                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                                bm25 = idf * ((tf * (self.k1 + 1.0)) / max(1e-9, denom))
                                scores[idx] += bm25 * 1.10
                                if len(reasons[idx]) < 3:
                                    reasons[idx].append(f"short-lev:{qt}->{cand}")

        # --- 2. IDF-Weighted Character-Trigram Fuzzy Scoring ---
        if q_tris:
            tri_acc: Dict[int, float] = defaultdict(float)
            max_tri_idf = math.log(1.0 + (len(self.docs) + 0.5) / 0.5)
            total_q_tri_idf = sum(self.trigram_idf.get(t, max_tri_idf) for t in q_tris)
            for t in q_tris:
                postings = self.trigram_postings.get(t)
                if not postings:
                    continue
                w = self.trigram_idf[t]
                for idx in postings:
                    tri_acc[idx] += w

            for idx, acc in tri_acc.items():
                ratio = acc / max(1e-9, total_q_tri_idf)
                if ratio >= 0.30:
                    # Gentle BM25-style trigram density normalization so huge chunks
                    # don't beat concise matches via incidental trigram volume
                    tri_len = self.doc_tri_counts[idx] if idx < len(self.doc_tri_counts) else self.avg_tri_count
                    dl_norm = 1.0 / (0.65 + 0.35 * (tri_len / max(1.0, self.avg_tri_count)))
                    dl_norm = max(0.55, min(1.30, dl_norm))
                    scores[idx] += ratio * 3.8 * dl_norm
                    if not reasons[idx]:
                        reasons[idx].append(f"trigram:{ratio:.2f}")

        # --- 3. Exact Phrase Bonus ---
        if len(q_clean) >= 4:
            for idx in list(scores.keys()):
                doc = self.docs[idx]
                if q_clean in doc.title.lower():
                    scores[idx] += 3.5
                    reasons[idx].insert(0, "title-exact")
                elif q_clean in doc.text.lower():
                    scores[idx] += 2.0

        # Filter by anti-false-positive floor
        direct_ranked = [
            (idx, sc) for idx, sc in scores.items() if sc >= self.min_direct_score
        ]
        direct_ranked.sort(key=lambda x: x[1], reverse=True)

        if not direct_ranked:
            return []

        hits: List[SearchHit] = []
        seen: Set[int] = set()
        direct_cap = max(1, top_k - (1 if enable_bridges and top_k >= 3 else 0))

        for idx, sc in direct_ranked[:direct_cap]:
            doc = self.docs[idx]
            seen.add(idx)
            hits.append(
                SearchHit(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    score=round(sc, 3),
                    match_type="DIRECT",
                    reason=", ".join(reasons[idx][:3]) or "direct",
                    snippet=doc.text[:180].strip(),
                    meta=dict(doc.meta),
                )
            )

        # --- 4. Multi-Anchor, Cross-File-Aware 1-Hop Associative Bridge Expansion ---
        # Merges static PMI graph neighbors AND dynamic Physarum trails (including disjoint pairs).
        if enable_bridges and len(hits) < top_k:
            anchors = direct_ranked[: max(1, bridge_anchors)]
            best_bridge: Dict[int, Tuple[float, str]] = {}

            for anchor_idx, anchor_sc in anchors:
                anchor_file = self.docs[anchor_idx].meta.get("file", "")
                trail_nbrs = self.trail_adj.get(anchor_idx, {})
                graph_seen: Set[int] = set()

                # Static PMI graph edges (boosted if reinforced by a trail)
                for nbr, pmi_w, shared_term in self.graph.get(anchor_idx, []):
                    graph_seen.add(nbr)
                    if nbr in seen:
                        continue
                    trail_boost = trail_nbrs.get(nbr, 0.0)
                    b_score = (anchor_sc * 0.42) * min(1.5, (pmi_w / 4.0) + trail_boost)
                    if prefer_cross_file and anchor_file:
                        nbr_file = self.docs[nbr].meta.get("file", "")
                        if nbr_file:
                            b_score *= 1.25 if nbr_file != anchor_file else 0.80
                    reason = (
                        f"1-hop via '{shared_term}' + trail"
                        if trail_boost > 0.0
                        else f"1-hop via '{shared_term}'"
                    )
                    prev = best_bridge.get(nbr)
                    if prev is None or b_score > prev[0]:
                        best_bridge[nbr] = (b_score, reason)

                # Pure Physarum trail edges (links even lexically disjoint docs!)
                for nbr, trail_w in trail_nbrs.items():
                    if nbr in seen or nbr in graph_seen:
                        continue
                    b_score = (anchor_sc * 0.42) * min(1.5, trail_w)
                    if prefer_cross_file and anchor_file:
                        nbr_file = self.docs[nbr].meta.get("file", "")
                        if nbr_file:
                            b_score *= 1.25 if nbr_file != anchor_file else 0.80
                    reason = f"1-hop via trail (w={trail_w:.2f})"
                    prev = best_bridge.get(nbr)
                    if prev is None or b_score > prev[0]:
                        best_bridge[nbr] = (b_score, reason)

            bridge_cands = sorted(best_bridge.items(), key=lambda kv: kv[1][0], reverse=True)
            for nbr, (b_sc, reason) in bridge_cands[: top_k - len(hits)]:
                doc = self.docs[nbr]
                seen.add(nbr)
                hits.append(
                    SearchHit(
                        doc_id=doc.doc_id,
                        title=doc.title,
                        score=round(b_sc, 3),
                        match_type="BRIDGE",
                        reason=reason,
                        snippet=doc.text[:180].strip(),
                        meta=dict(doc.meta),
                    )
                )

        return hits

    def stats(self) -> Dict[str, object]:
        total_edges = sum(len(v) for v in self.graph.values()) // 2
        files = {d.meta.get("file", d.doc_id) for d in self.docs}
        langs = Counter(d.meta.get("lang", "plain") for d in self.docs)
        return {
            "chunks": len(self.docs),
            "files": len(files),
            "vocab_tokens": len(self.token_postings),
            "short_vocab_tokens": len(self.short_vocab),
            "trigrams": len(self.trigram_postings),
            "graph_edges": total_edges,
            "active_trails": len(self.trails),
            "avg_chunk_tokens": round(self.avg_dl, 1),
            "langs": dict(langs),
        }

    def save(
        self,
        cache_path: str,
        manifest: Optional[Dict[str, List[int]]] = None,
    ) -> None:
        """Persist documents, precomputed graph, inverted indexes, and trails as gzipped JSON."""
        payload = {
            "version": CACHE_VERSION,
            "config": {
                "k1": self.k1,
                "b": self.b,
                "max_degree": self.max_degree,
                "min_pmi": self.min_pmi,
                "min_direct_score": self.min_direct_score,
                "decay_rate": self.decay_rate,
                "max_term_df": self.max_term_df,
                "max_trigram_chars": self.max_trigram_chars,
            },
            "manifest": manifest or {},
            "docs": [[d.doc_id, d.title, d.text, d.meta] for d in self.docs],
            "doc_lengths": self.doc_lengths,
            "avg_dl": self.avg_dl,
            "doc_tri_counts": self.doc_tri_counts,
            "avg_tri_count": self.avg_tri_count,
            "token_postings": {k: v for k, v in self.token_postings.items()},
            "token_idf": self.token_idf,
            "trigram_postings": {k: sorted(v) for k, v in self.trigram_postings.items()},
            "trigram_idf": self.trigram_idf,
            "graph": {str(u): nbrs for u, nbrs in self.graph.items()},
            "trails": [
                [self.docs[u].doc_id, self.docs[v].doc_id, w]
                for (u, v), w in self.trails.items()
                if u < len(self.docs) and v < len(self.docs)
            ],
        }
        parent = os.path.dirname(os.path.abspath(cache_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with gzip.open(cache_path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))

    @classmethod
    def load(cls, cache_path: str) -> Tuple["PhysarumIndex", Dict[str, List[int]]]:
        """Restore a persisted PhysarumIndex + file manifest without re-tokenizing."""
        with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        if payload.get("version") != CACHE_VERSION:
            raise ValueError(f"Unsupported cache version: {payload.get('version')}")

        cfg = payload.get("config", {})
        idx = cls(
            k1=cfg.get("k1", 1.5),
            b=cfg.get("b", 0.75),
            max_degree=cfg.get("max_degree", 8),
            min_pmi=cfg.get("min_pmi", 1.2),
            min_direct_score=cfg.get("min_direct_score", 1.35),
            decay_rate=cfg.get("decay_rate", 0.96),
            max_term_df=cfg.get("max_term_df", 40),
            max_trigram_chars=cfg.get("max_trigram_chars", 4000),
        )
        idx.docs = [Document(d[0], d[1], d[2], d[3]) for d in payload["docs"]]
        idx.doc_id_to_idx = {d.doc_id: i for i, d in enumerate(idx.docs)}
        idx.doc_lengths = payload["doc_lengths"]
        idx.avg_dl = payload["avg_dl"]
        idx.doc_tri_counts = payload.get("doc_tri_counts", [])
        idx.avg_tri_count = payload.get("avg_tri_count", 1.0)

        idx.token_postings = defaultdict(
            list,
            {k: [(p[0], p[1]) for p in v] for k, v in payload["token_postings"].items()},
        )
        idx.token_idf = payload["token_idf"]
        for tok in idx.token_postings:
            if 3 <= len(tok) <= 5:
                idx.short_vocab.add(tok)
        for tok in sorted(idx.short_vocab):
            idx.short_vocab_by_len[len(tok)].append(tok)

        idx.trigram_postings = defaultdict(
            set, {k: set(v) for k, v in payload["trigram_postings"].items()}
        )
        idx.trigram_idf = payload["trigram_idf"]
        idx.graph = defaultdict(
            list,
            {int(u): [(e[0], e[1], e[2]) for e in nbrs] for u, nbrs in payload["graph"].items()},
        )
        for id_a, id_b, w in payload.get("trails", []):
            idx._set_trail_raw(id_a, id_b, float(w))

        return idx, payload.get("manifest", {})


# ---------------------------------------------------------------------------
# Structure-Aware File Loaders & Chunkers (Zero-Dependency)
# ---------------------------------------------------------------------------

LEAN_DECL_RE = re.compile(
    r"^(?:(?:private|protected|noncomputable|partial|unsafe|local|scoped)\s+)*"
    r"(theorem|lemma|def|abbrev|structure|class|inductive|instance|axiom|opaque|macro|syntax|elab)\s+"
    r"([A-Za-z_][A-Za-z0-9_'.]*)"
)

RUST_ITEM_RE = re.compile(
    r"^(?:pub(?:\([^)]*\))?\s+)?"
    r"(?:(?:default|unsafe|const|async|extern(?:\s+\"[^\"]*\")?)\s+)*"
    r"(fn|struct|enum|trait|impl|const|static|type|mod|macro_rules!)\s*"
    r"([A-Za-z_][A-Za-z0-9_:<>,\s]*)"
)

PY_DEF_RE = re.compile(r"^(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
MD_HEAD_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
TEX_SEC_RE = re.compile(
    r"\\(?:section|subsection|subsubsection|chapter|begin\{(?:theorem|lemma|proposition|definition|corollary)\})\*?(?:\[[^\]]*\])?\{?([^}\n]*)\}?"
)


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _emit_bounded(
    docs: List[Document],
    rel: str,
    title: str,
    text: str,
    line_start: int,
    line_end: int,
    lang: str,
    symbol: str = "",
    max_chars: int = 2400,
) -> None:
    cleaned = _collapse_ws(text)
    if len(cleaned) < 20:
        return
    base_meta = {
        "file": rel,
        "line_start": str(line_start),
        "line_end": str(line_end),
        "lang": lang,
    }
    if symbol:
        base_meta["symbol"] = symbol
    if len(cleaned) <= max_chars:
        docs.append(Document(f"{rel}#L{line_start}-{line_end}", title, cleaned, base_meta))
        return
    # Split long declarations/sections cleanly on word boundaries
    part = 1
    pos = 0
    while pos < len(cleaned):
        end = min(len(cleaned), pos + max_chars)
        if end < len(cleaned):
            sp = cleaned.rfind(" ", pos + max_chars // 2, end)
            if sp > pos:
                end = sp
        piece = cleaned[pos:end].strip()
        if len(piece) >= 20:
            docs.append(
                Document(
                    f"{rel}#L{line_start}-{line_end}.{part}",
                    title,
                    piece,
                    dict(base_meta),
                )
            )
            part += 1
        pos = end


def chunk_lean(raw: str, rel: str, fn: str) -> List[Document]:
    """Declaration-aware Lean 4 chunker keeping /-- docstrings attached to theorems/defs."""
    lines = raw.splitlines()
    docs: List[Document] = []
    n = len(lines)
    i = 0

    pending_lines: List[str] = []
    pending_start: Optional[int] = None

    cur_title: Optional[str] = None
    cur_symbol: str = ""
    cur_lines: List[str] = []
    cur_start: int = 1

    def flush_current(end_line: int) -> None:
        nonlocal cur_title, cur_symbol, cur_lines
        if cur_title and cur_lines:
            _emit_bounded(
                docs, rel, cur_title, "\n".join(cur_lines),
                cur_start, end_line, "lean", cur_symbol,
            )
        cur_title = None
        cur_symbol = ""
        cur_lines = []

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Module doc comment block `/-! ... -/`
        if stripped.startswith("/-!"):
            flush_current(i)
            block_start = i + 1
            block = [line]
            while "-/" not in line and i + 1 < n:
                i += 1
                line = lines[i]
                block.append(line)
            _emit_bounded(
                docs, rel, f"{fn} :: module doc", "\n".join(block),
                block_start, i + 1, "lean", "module_doc",
            )
            pending_lines.clear()
            pending_start = None
            i += 1
            continue

        # Docstring `/-- ... -/` or `@[...]` attribute preceding a declaration
        if stripped.startswith("/--"):
            flush_current(i)
            if pending_start is None:
                pending_start = i + 1
            pending_lines.append(line)
            while "-/" not in line and i + 1 < n:
                i += 1
                line = lines[i]
                pending_lines.append(line)
            i += 1
            continue

        if stripped.startswith("@[") and cur_title is None:
            if pending_start is None:
                pending_start = i + 1
            pending_lines.append(line)
            i += 1
            continue

        # Top-level Lean declaration (col 0 or shallow indent inside namespace)
        m = LEAN_DECL_RE.match(stripped) if not line.startswith("  ") else None
        if m:
            flush_current(i)
            kind, name = m.group(1), m.group(2)
            cur_start = pending_start if pending_start is not None else (i + 1)
            cur_lines = list(pending_lines) + [line]
            pending_lines.clear()
            pending_start = None
            cur_title = f"{fn} :: {kind} {name}"
            cur_symbol = name
            i += 1
            continue

        if cur_title is not None:
            cur_lines.append(line)
        elif stripped and not stripped.startswith(("import ", "open ", "namespace ", "end ", "set_option ")):
            if pending_start is None:
                pending_start = i + 1
            pending_lines.append(line)
        i += 1

    flush_current(n)
    if pending_lines and not docs:
        _emit_bounded(docs, rel, fn, "\n".join(pending_lines), pending_start or 1, n, "lean")
    return docs


def chunk_rust(raw: str, rel: str, fn: str) -> List[Document]:
    """Item-aware Rust chunker attaching /// docs & #[...] attrs to fn/struct/enum/trait/impl."""
    lines = raw.splitlines()
    docs: List[Document] = []
    n = len(lines)

    # Capture leading //! module docs
    mod_lines: List[str] = []
    mod_start: Optional[int] = None
    mod_end: int = 1

    pending_lines: List[str] = []
    pending_start: Optional[int] = None

    cur_title: Optional[str] = None
    cur_symbol: str = ""
    cur_lines: List[str] = []
    cur_start: int = 1
    brace_depth = 0

    def flush_current(end_line: int) -> None:
        nonlocal cur_title, cur_symbol, cur_lines
        if cur_title and cur_lines:
            _emit_bounded(
                docs, rel, cur_title, "\n".join(cur_lines),
                cur_start, end_line, "rs", cur_symbol,
            )
        cur_title = None
        cur_symbol = ""
        cur_lines = []

    for i, line in enumerate(lines):
        stripped = line.strip()

        if stripped.startswith("//!"):
            if mod_start is None:
                mod_start = i + 1
            mod_lines.append(stripped[3:].strip())
            mod_end = i + 1
            continue

        if mod_lines and not stripped.startswith("//!") and stripped:
            _emit_bounded(
                docs, rel, f"{fn} :: module doc", "\n".join(mod_lines),
                mod_start or 1, mod_end, "rs", "module_doc",
            )
            mod_lines.clear()

        # Check for doc comments / attributes at top-level or impl-method level (depth <= 1)
        if brace_depth <= 1 and (stripped.startswith("///") or stripped.startswith("#[")):
            if cur_title is not None:
                flush_current(i)
            if pending_start is None:
                pending_start = i + 1
            pending_lines.append(line)
            continue

        # Check for item header at depth <= 1
        m = RUST_ITEM_RE.match(stripped) if brace_depth <= 1 else None
        if m:
            kind = m.group(1)
            raw_name = m.group(2).split("{")[0].split("(")[0].split(";")[0].split("=")[0].strip()
            # Keep `impl` container open so its methods get individual chunks at depth 1
            if kind == "impl" and brace_depth == 0:
                flush_current(i)
                pending_lines.clear()
                pending_start = None
                brace_depth += line.count("{") - line.count("}")
                continue
            flush_current(i)
            cur_start = pending_start if pending_start is not None else (i + 1)
            cur_lines = list(pending_lines) + [line]
            pending_lines.clear()
            pending_start = None
            cur_symbol = raw_name or kind
            cur_title = f"{fn} :: {kind} {cur_symbol}".strip()
            brace_depth += line.count("{") - line.count("}")
            continue

        if cur_title is not None:
            cur_lines.append(line)
        brace_depth = max(0, brace_depth + line.count("{") - line.count("}"))

    if mod_lines:
        _emit_bounded(
            docs, rel, f"{fn} :: module doc", "\n".join(mod_lines),
            mod_start or 1, mod_end, "rs", "module_doc",
        )
    flush_current(n)
    if not docs and raw.strip():
        _emit_bounded(docs, rel, fn, raw, 1, n, "rs")
    return docs


def chunk_python(raw: str, rel: str, fn: str) -> List[Document]:
    """Top-level def/class chunker for Python files."""
    lines = raw.splitlines()
    docs: List[Document] = []
    n = len(lines)
    cur_title = f"{fn} :: module"
    cur_symbol = "module"
    cur_start = 1
    cur_lines: List[str] = []
    pending_dec: List[str] = []
    pending_start: Optional[int] = None

    for i, line in enumerate(lines):
        if line.startswith("@"):
            if pending_start is None:
                pending_start = i + 1
            pending_dec.append(line)
            continue
        m = PY_DEF_RE.match(line)
        if m:
            if cur_lines:
                _emit_bounded(docs, rel, cur_title, "\n".join(cur_lines), cur_start, i, "py", cur_symbol)
            kind, name = m.group(1), m.group(2)
            cur_start = pending_start if pending_start is not None else (i + 1)
            cur_lines = list(pending_dec) + [line]
            pending_dec.clear()
            pending_start = None
            cur_title = f"{fn} :: {kind} {name}"
            cur_symbol = name
        else:
            if pending_dec:
                cur_lines.extend(pending_dec)
                pending_dec.clear()
                pending_start = None
            cur_lines.append(line)

    if cur_lines:
        _emit_bounded(docs, rel, cur_title, "\n".join(cur_lines), cur_start, n, "py", cur_symbol)
    return docs


def chunk_markdown(raw: str, rel: str, fn: str) -> List[Document]:
    """Heading-aware Markdown chunker preserving section breadcrumbs & line numbers."""
    lines = raw.splitlines()
    docs: List[Document] = []
    heading_stack: List[Tuple[int, str]] = []
    buf: List[str] = []
    buf_start = 1

    def cur_title() -> str:
        if not heading_stack:
            return fn
        crumb = " > ".join(h for _, h in heading_stack[-3:])
        return f"{fn} :: {crumb}"

    def flush(end_line: int) -> None:
        nonlocal buf
        if buf:
            text = "\n".join(buf)
            _emit_bounded(docs, rel, cur_title(), text, buf_start, end_line, "md", max_chars=1600)
            buf = []

    for i, line in enumerate(lines):
        m = MD_HEAD_RE.match(line)
        if m:
            flush(i)
            lvl = len(m.group(1))
            hdr = m.group(2).strip("# ").strip()
            while heading_stack and heading_stack[-1][0] >= lvl:
                heading_stack.pop()
            heading_stack.append((lvl, hdr))
            buf_start = i + 1
            buf = [hdr]
        elif not line.strip() and sum(len(x) for x in buf) >= 900:
            flush(i)
            buf_start = i + 2
        else:
            if not buf and line.strip():
                buf_start = i + 1
            buf.append(line)
    flush(len(lines))
    return docs


def _summarize_json_value(v: object, depth: int = 0) -> object:
    """Compact large numeric arrays/matrices inside JSON so data dumps don't explode chunk counts."""
    if isinstance(v, list):
        if len(v) > 16 and all(isinstance(x, (int, float, list)) for x in v[:16]):
            return f"<numeric_array len={len(v)}>"
        if depth >= 3 and len(v) > 8:
            return f"<array len={len(v)}>"
        return [_summarize_json_value(x, depth + 1) for x in v[:16]]
    if isinstance(v, dict):
        if depth >= 3 and len(v) > 12:
            return f"<object keys={len(v)}>"
        return {k: _summarize_json_value(val, depth + 1) for k, val in list(v.items())[:24]}
    return v


def chunk_structured_data(raw: str, rel: str, fn: str, ext: str) -> List[Document]:
    """Chunker for .json, .yaml/.yml, and .toml files (compacts numeric data dumps)."""
    docs: List[Document] = []
    lang = ext.lstrip(".")
    if ext == ".json":
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                # Cap per-file JSON chunks so massive key-value datasets summarize cleanly
                items = list(obj.items())
                if len(items) > 24:
                    summary = _summarize_json_value(obj, depth=0)
                    rendered = json.dumps(summary, ensure_ascii=False)
                    _emit_bounded(docs, rel, f"{fn} :: summary ({len(items)} keys)", rendered, 1, 1, lang, "summary")
                    return docs
                for idx, (k, v) in enumerate(items, 1):
                    compact = _summarize_json_value(v, depth=0)
                    rendered = f"{k}: {json.dumps(compact, ensure_ascii=False)}"
                    _emit_bounded(docs, rel, f"{fn} :: {k}", rendered, idx, idx, lang, str(k), max_chars=1600)
                if docs:
                    return docs
            elif isinstance(obj, list):
                summary = _summarize_json_value(obj, depth=0)
                rendered = json.dumps(summary, ensure_ascii=False)
                _emit_bounded(docs, rel, f"{fn} :: list ({len(obj)} items)", rendered, 1, 1, lang, "list")
                if docs:
                    return docs
        except Exception:
            pass
    elif ext == ".toml":
        lines = raw.splitlines()
        cur_sec = "root"
        cur_start = 1
        buf: List[str] = []
        for i, line in enumerate(lines):
            st = line.strip()
            if st.startswith("[") and st.endswith("]"):
                if buf:
                    _emit_bounded(docs, rel, f"{fn} :: {cur_sec}", "\n".join(buf), cur_start, i, lang, cur_sec)
                cur_sec = st.strip("[] ")
                cur_start = i + 1
                buf = [line]
            else:
                buf.append(line)
        if buf:
            _emit_bounded(docs, rel, f"{fn} :: {cur_sec}", "\n".join(buf), cur_start, len(lines), lang, cur_sec)
        if docs:
            return docs
    elif ext in (".yaml", ".yml"):
        lines = raw.splitlines()
        cur_key = "root"
        cur_start = 1
        buf = []
        for i, line in enumerate(lines):
            if line and not line[0].isspace() and not line.startswith("#") and ":" in line:
                if buf:
                    _emit_bounded(docs, rel, f"{fn} :: {cur_key}", "\n".join(buf), cur_start, i, lang, cur_key)
                cur_key = line.split(":", 1)[0].strip()
                cur_start = i + 1
                buf = [line]
            else:
                buf.append(line)
        if buf:
            _emit_bounded(docs, rel, f"{fn} :: {cur_key}", "\n".join(buf), cur_start, len(lines), lang, cur_key)
        if docs:
            return docs

    return chunk_plain(raw, rel, fn, lang=lang)


def chunk_tex(raw: str, rel: str, fn: str) -> List[Document]:
    """Section/theorem-aware LaTeX chunker."""
    lines = raw.splitlines()
    docs: List[Document] = []
    cur_title = fn
    cur_start = 1
    buf: List[str] = []
    for i, line in enumerate(lines):
        m = TEX_SEC_RE.search(line)
        if m:
            if buf:
                _emit_bounded(docs, rel, cur_title, "\n".join(buf), cur_start, i, "tex")
            sec = m.group(1).strip() or "section"
            cur_title = f"{fn} :: {sec}"
            cur_start = i + 1
            buf = [line]
        else:
            buf.append(line)
    if buf:
        _emit_bounded(docs, rel, cur_title, "\n".join(buf), cur_start, len(lines), "tex")
    return docs


def chunk_plain(raw: str, rel: str, fn: str, lang: str = "txt") -> List[Document]:
    """Blank-line paragraph chunker with line ranges."""
    docs: List[Document] = []
    lines = raw.splitlines()
    buf: List[str] = []
    start = 1
    for i, line in enumerate(lines):
        if not line.strip():
            if buf:
                _emit_bounded(docs, rel, fn, "\n".join(buf), start, i, lang)
                buf = []
            start = i + 2
        else:
            if not buf:
                start = i + 1
            buf.append(line)
    if buf:
        _emit_bounded(docs, rel, fn, "\n".join(buf), start, len(lines), lang)
    if not docs and raw.strip():
        _emit_bounded(docs, rel, fn, raw, 1, max(1, len(lines)), lang)
    return docs


def read_docx_text(fp: str) -> str:
    """Zero-dependency .docx paragraph extractor via stdlib zipfile + ElementTree."""
    with zipfile.ZipFile(fp, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paras: List[str] = []
    for p in root.findall(".//w:p", ns):
        texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
        if texts:
            paras.append("".join(texts))
    return "\n\n".join(paras)


def read_legacy_doc_text(fp: str) -> str:
    """Best-effort zero-dependency printable text extraction for legacy binary .doc files."""
    with open(fp, "rb") as fh:
        data = fh.read()
    # Prefer UTF-16LE runs (Word's internal Unicode stream) and clean ASCII runs
    chunks: List[str] = []
    for m in re.finditer(rb"(?:[\x20-\x7e]\x00){12,}", data):
        try:
            s = m.group(0).decode("utf-16le", errors="ignore").strip()
            if len(s) >= 20 and sum(c.isalpha() for c in s) >= len(s) * 0.45:
                chunks.append(s)
        except Exception:
            pass
    if not chunks:
        for m in re.finditer(rb"[\x20-\x7e]{20,}", data):
            s = m.group(0).decode("ascii", errors="ignore").strip()
            if sum(c.isalpha() for c in s) >= len(s) * 0.50:
                chunks.append(s)
    return "\n\n".join(chunks)


def _should_skip_dir(dirname: str) -> bool:
    low = dirname.lower()
    if low in SKIP_DIRS or low.startswith("."):
        return True
    if low.startswith("target_") or low.startswith("target-"):
        return True
    return False


def scan_folder_manifest(
    folder: str,
    exts: Tuple[str, ...] = DEFAULT_EXTS,
    max_file_bytes: int = 512 * 1024,
) -> Tuple[List[Tuple[str, str]], Dict[str, List[int]]]:
    """Walk `folder` with build/vendor directory pruning, returning (files, mtime/size manifest)."""
    exts_low = tuple(e.lower() if e.startswith(".") else f".{e.lower()}" for e in exts)
    files_out: List[Tuple[str, str]] = []
    manifest: Dict[str, List[int]] = {}

    for root, dirnames, files in os.walk(folder):
        dirnames[:] = sorted(d for d in dirnames if not _should_skip_dir(d))
        for fn in sorted(files):
            fn_low = fn.lower()
            if fn_low in SKIP_FILES or not fn_low.endswith(exts_low):
                continue
            fp = os.path.join(root, fn)
            try:
                st = os.stat(fp)
            except OSError:
                continue
            if st.st_size == 0 or st.st_size > max_file_bytes:
                continue
            rel = os.path.relpath(fp, folder).replace("\\", "/")
            files_out.append((fp, rel))
            manifest[rel] = [st.st_mtime_ns, st.st_size]
    return files_out, manifest


def load_folder(
    folder: str,
    exts: Tuple[str, ...] = DEFAULT_EXTS,
    max_file_bytes: int = 512 * 1024,
) -> List[Document]:
    """Load and structure-chunk supported documents under `folder` (read-only)."""
    files_out, _ = scan_folder_manifest(folder, exts=exts, max_file_bytes=max_file_bytes)
    return _load_files(files_out)


def _load_files(files_out: Sequence[Tuple[str, str]]) -> List[Document]:
    docs: List[Document] = []
    for fp, rel in files_out:
        fn = os.path.basename(fp)
        ext = os.path.splitext(fn)[1].lower()
        try:
            if ext == ".docx":
                raw = read_docx_text(fp)
                docs.extend(chunk_plain(raw, rel, fn, lang="docx"))
                continue
            if ext == ".doc":
                raw = read_legacy_doc_text(fp)
                docs.extend(chunk_plain(raw, rel, fn, lang="doc"))
                continue
            with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                raw = fh.read()
        except Exception:
            continue

        if not raw.strip():
            continue
        if ext == ".lean":
            docs.extend(chunk_lean(raw, rel, fn))
        elif ext == ".rs":
            docs.extend(chunk_rust(raw, rel, fn))
        elif ext == ".py":
            docs.extend(chunk_python(raw, rel, fn))
        elif ext in (".md", ".rst"):
            docs.extend(chunk_markdown(raw, rel, fn))
        elif ext == ".tex":
            docs.extend(chunk_tex(raw, rel, fn))
        elif ext in (".json", ".yaml", ".yml", ".toml"):
            docs.extend(chunk_structured_data(raw, rel, fn, ext))
        else:
            docs.extend(chunk_plain(raw, rel, fn, lang=ext.lstrip(".") or "txt"))
    return docs


def load_or_build_folder(
    folder: str,
    cache_path: Optional[str] = None,
    exts: Tuple[str, ...] = DEFAULT_EXTS,
    max_file_bytes: int = 512 * 1024,
) -> Tuple[PhysarumIndex, bool]:
    """
    Load from `cache_path` if the folder's file manifest is unchanged; otherwise rebuild
    (preserving any previously reinforced trails) and update the cache.
    Returns (index, from_cache).
    """
    files_out, manifest = scan_folder_manifest(folder, exts=exts, max_file_bytes=max_file_bytes)
    prior_trails: List[Tuple[str, str, float]] = []

    if cache_path and os.path.exists(cache_path):
        try:
            cached_idx, cached_manifest = PhysarumIndex.load(cache_path)
            if cached_manifest == manifest:
                return cached_idx, True
            for (u, v), w in cached_idx.trails.items():
                if u < len(cached_idx.docs) and v < len(cached_idx.docs):
                    prior_trails.append((cached_idx.docs[u].doc_id, cached_idx.docs[v].doc_id, w))
        except Exception:
            pass

    docs = _load_files(files_out)
    idx = PhysarumIndex()
    idx.build(docs)
    for id_a, id_b, w in prior_trails:
        idx._set_trail_raw(id_a, id_b, w)
    if cache_path:
        idx.save(cache_path, manifest=manifest)
    return idx, False


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in args
    show_stats = "--stats" in args
    no_cross = "--no-cross-file" in args
    args = [a for a in args if a not in ("--json", "--stats", "--no-cross-file")]

    top_k = 5
    if "--top" in args:
        ti = args.index("--top")
        if ti + 1 < len(args):
            top_k = max(1, int(args[ti + 1]))
            del args[ti : ti + 2]

    cache_path: Optional[str] = None
    if "--cache" in args:
        ci = args.index("--cache")
        if ci + 1 < len(args):
            cache_path = args[ci + 1]
            del args[ci : ci + 2]

    exts: Tuple[str, ...] = DEFAULT_EXTS
    if "--ext" in args:
        ei = args.index("--ext")
        if ei + 1 < len(args):
            exts = tuple(e.strip() for e in args[ei + 1].split(",") if e.strip())
            del args[ei : ei + 2]

    reinforce_pair: Optional[Tuple[str, str]] = None
    if "--reinforce" in args:
        ri = args.index("--reinforce")
        if ri + 2 < len(args):
            reinforce_pair = (args[ri + 1], args[ri + 2])
            del args[ri : ri + 3]

    if not args or (not show_stats and not reinforce_pair and len(args) < 2):
        print(
            'Usage: python physarum.py <folder> "<query>" [--top 5] [--json] '
            "[--cache idx.json.gz] [--ext .lean,.rs,.md] [--stats] "
            "[--reinforce <doc_id_a> <doc_id_b>]"
        )
        return 1

    folder = args[0]
    t0 = time.perf_counter()
    idx, from_cache = load_or_build_folder(folder, cache_path=cache_path, exts=exts)
    t_idx = (time.perf_counter() - t0) * 1000

    if reinforce_pair:
        ok = idx.reinforce_trail(reinforce_pair[0], reinforce_pair[1])
        if ok and cache_path:
            _, manifest = scan_folder_manifest(folder, exts=exts)
            idx.save(cache_path, manifest=manifest)
        if as_json:
            print(json.dumps({"reinforced": ok, "pair": list(reinforce_pair), "active_trails": len(idx.trails)}))
        else:
            status = "Reinforced" if ok else "Failed (doc_id not found or identical)"
            print(f"{status}: {reinforce_pair[0]} <-> {reinforce_pair[1]} (active trails: {len(idx.trails)})")
        if len(args) < 2 and not show_stats:
            return 0 if ok else 1

    if show_stats:
        st = idx.stats()
        st["load_ms"] = round(t_idx, 2)
        st["from_cache"] = from_cache
        if as_json:
            print(json.dumps(st, indent=2))
        else:
            mode = "cache" if from_cache else "fresh build"
            print(f"Physarum Index ({mode}, {t_idx:.1f} ms):")
            for k, v in st.items():
                if k not in ("load_ms", "from_cache"):
                    print(f"  {k}: {v}")
        if len(args) < 2:
            return 0

    query = " ".join(args[1:])
    t1 = time.perf_counter()
    hits = idx.search(query, top_k=top_k, prefer_cross_file=not no_cross)
    t_q = (time.perf_counter() - t1) * 1000

    if as_json:
        print(
            json.dumps(
                {
                    "docs_indexed": len(idx.docs),
                    "from_cache": from_cache,
                    "index_ms": round(t_idx, 2),
                    "query_ms": round(t_q, 3),
                    "hits": [h.__dict__ for h in hits],
                },
                indent=2,
            )
        )
    else:
        mode = "cached" if from_cache else "built"
        print(
            f"Indexed {len(idx.docs)} chunks ({mode} in {t_idx:.1f} ms) | "
            f"Query '{query}' ({t_q:.3f} ms) -> {len(hits)} hit(s)\n"
        )
        for h in hits:
            loc = ""
            if h.meta.get("line_start"):
                loc = f" [L{h.meta['line_start']}-{h.meta.get('line_end', '')}]"
            print(f"[{h.match_type:6s} | score={h.score:5.2f} | {h.reason}] {h.title} ({h.doc_id}){loc}")
            print(f"  {h.snippet}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
