#!/usr/bin/env python3
"""
physarum.py — Zero-dependency local associative memory & search engine (v2).

Architecture (Pure Python Standard Library, 0% GPU):
  1. BM25 lexical scoring (exact & multi-term relevance with length normalization)
  2. IDF-weighted character trigrams (typo-tolerant fuzzy recall)
  3. Bounded Levenshtein fallback for short tokens/acronyms (len <= 4, e.g. SQL/JWT/API)
  4. PMI-filtered, degree-capped 1-hop associative graph (prevents super-hub pollution)
  5. Optional damped trail reinforcement & decay (true Physarum usage adaptation)

CLI Usage:
  python physarum.py <folder> "<query>" [--top 5] [--json]
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

TOKEN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "into", "your", "have",
    "will", "what", "when", "where", "which", "about", "there", "their", "then",
    "than", "them", "they", "were", "been", "being", "also", "just", "only",
    "some", "more", "most", "very", "such", "each", "other", "over", "under",
    "after", "before", "between", "through", "during", "without", "within",
    "could", "would", "should", "might", "must", "can", "not", "are", "was",
    "but", "you", "all", "any", "one", "two", "use", "used", "using",
}


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) >= 2 and t not in STOPWORDS]


def char_trigrams(text: str) -> Set[str]:
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return set()
    padded = f"  {cleaned}  "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def levenshtein_bounded(a: str, b: str, max_dist: int = 1) -> int:
    """Fast bounded Levenshtein distance; returns max_dist + 1 if distance exceeds max_dist."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(la + 1))
    for j in range(1, lb + 1):
        curr = [j] + [0] * la
        row_min = j
        bj = b[j - 1]
        for i in range(1, la + 1):
            cost = 0 if a[i - 1] == bj else 1
            val = min(prev[i] + 1, curr[i - 1] + 1, prev[i - 1] + cost)
            curr[i] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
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
    ) -> None:
        self.k1 = k1
        self.b = b
        self.max_degree = max_degree
        self.min_pmi = min_pmi
        self.min_direct_score = min_direct_score
        self.decay_rate = decay_rate

        self.docs: List[Document] = []
        self.doc_tokens: List[Counter] = []
        self.doc_lengths: List[int] = []
        self.avg_dl: float = 1.0

        # Inverted indexes
        self.token_postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.token_idf: Dict[str, float] = {}
        self.short_vocab: Set[str] = set()  # 2..5 char tokens for Levenshtein recovery

        self.trigram_postings: Dict[str, Set[int]] = defaultdict(set)
        self.trigram_idf: Dict[str, float] = {}

        # PMI-filtered, degree-capped 1-hop associative graph: doc_idx -> [(neighbor_idx, weight, shared_term)]
        self.graph: Dict[int, List[Tuple[int, float, str]]] = defaultdict(list)

        # Damped Physarum usage trails (edge (u, v) -> reinforcement boost)
        self.trails: Dict[Tuple[int, int], float] = {}

    def build(self, documents: Sequence[Document]) -> None:
        self.docs = list(documents)
        n = len(self.docs)
        if n == 0:
            return

        self.doc_tokens = []
        self.doc_lengths = []
        self.token_postings.clear()
        self.trigram_postings.clear()
        self.short_vocab.clear()
        self.graph.clear()

        doc_term_sets: List[Set[str]] = []

        for idx, doc in enumerate(self.docs):
            combined = f"{doc.title} {doc.title} {doc.text}"
            toks = tokenize(combined)
            counts = Counter(toks)
            self.doc_tokens.append(counts)
            self.doc_lengths.append(len(toks))
            doc_term_sets.append(set(counts.keys()))

            for tok, tf in counts.items():
                self.token_postings[tok].append((idx, tf))
                if 2 <= len(tok) <= 5:
                    self.short_vocab.add(tok)

            # Index trigrams over title + first 800 chars (fast & high-signal)
            for tri in char_trigrams(f"{doc.title} {doc.text[:800]}"):
                self.trigram_postings[tri].add(idx)

        self.avg_dl = sum(self.doc_lengths) / max(1, n)

        # Compute BM25 IDF for tokens & IDF for trigrams
        for tok, plist in self.token_postings.items():
            df = len(plist)
            self.token_idf[tok] = math.log(1.0 + (n - df + 0.5) / (df + 0.5))

        for tri, dset in self.trigram_postings.items():
            df = len(dset)
            self.trigram_idf[tri] = math.log(1.0 + (n - df + 0.5) / (df + 0.5))

        # Build PMI-filtered, degree-capped 1-hop associative graph
        # Ignore high-DF super-hub tokens (> 20% of corpus) and rare singletons (df < 2)
        max_hub_df = max(3, int(n * 0.20))
        pair_scores: Dict[Tuple[int, int], Tuple[float, str]] = {}

        for tok, plist in self.token_postings.items():
            df = len(plist)
            if df < 2 or df > max_hub_df or len(tok) < 3:
                continue
            # PMI-inspired specificity weight: rare shared concepts beat generic hubs
            p_tok = df / n
            pmi_w = math.log2(1.0 / p_tok)
            if pmi_w < self.min_pmi:
                continue
            doc_ids = [d_idx for d_idx, _ in plist]
            # Cap pairwise fan-out for safety on large corpora
            if len(doc_ids) > 40:
                doc_ids = doc_ids[:40]
            for i in range(len(doc_ids)):
                u = doc_ids[i]
                for j in range(i + 1, len(doc_ids)):
                    v = doc_ids[j]
                    key = (u, v) if u < v else (v, u)
                    prev_w, prev_t = pair_scores.get(key, (0.0, tok))
                    best_t = tok if pmi_w > prev_w else prev_t
                    pair_scores[key] = (prev_w + pmi_w, best_t)

        # Keep top `max_degree` strongest neighbors per node (prevents graph hairball)
        adj_tmp: Dict[int, List[Tuple[int, float, str]]] = defaultdict(list)
        for (u, v), (w, best_t) in pair_scores.items():
            if w >= self.min_pmi * 1.4:
                adj_tmp[u].append((v, w, best_t))
                adj_tmp[v].append((u, w, best_t))

        for u, nbrs in adj_tmp.items():
            nbrs.sort(key=lambda x: x[1], reverse=True)
            self.graph[u] = nbrs[: self.max_degree]

    def reinforce_trail(self, doc_id_a: str, doc_id_b: str, amount: float = 0.35) -> None:
        """Damped Physarum trail reinforcement between two co-accessed documents."""
        id_map = {d.doc_id: i for i, d in enumerate(self.docs)}
        if doc_id_a not in id_map or doc_id_b not in id_map:
            return
        u, v = id_map[doc_id_a], id_map[doc_id_b]
        if u == v:
            return
        key = (u, v) if u < v else (v, u)
        # Apply gentle global decay before reinforcing so old topics never lock out new ones
        for k in list(self.trails.keys()):
            self.trails[k] *= self.decay_rate
            if self.trails[k] < 0.02:
                del self.trails[k]
        # Damped saturation cap at 2.0
        self.trails[key] = min(2.0, self.trails.get(key, 0.0) + amount)

    def search(self, query: str, top_k: int = 5, enable_bridges: bool = True) -> List[SearchHit]:
        if not self.docs or not query or not query.strip():
            return []

        q_clean = query.strip().lower()
        q_tokens = tokenize(q_clean)
        q_tris = char_trigrams(q_clean)

        scores: Dict[int, float] = defaultdict(float)
        reasons: Dict[int, List[str]] = defaultdict(list)

        # --- 1. Exact BM25 + Short-Token Levenshtein Recovery ---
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
            elif 2 <= len(qt) <= 5:
                # Recover 1-edit typos in short tokens/acronyms (e.g. 'sqk'->'sql', 'jtw'->'jwt')
                for cand in self.short_vocab:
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
                # Require meaningful IDF-weighted trigram coverage to block random noise
                if ratio >= 0.30:
                    scores[idx] += ratio * 3.8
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
                )
            )

        # --- 4. PMI-Filtered, Degree-Capped 1-Hop Associative Bridge Expansion ---
        if enable_bridges and len(hits) < top_k:
            anchor_idx, anchor_sc = direct_ranked[0]
            bridge_cands: List[Tuple[int, float, str]] = []
            for nbr, pmi_w, shared_term in self.graph.get(anchor_idx, []):
                if nbr in seen:
                    continue
                edge_key = (anchor_idx, nbr) if anchor_idx < nbr else (nbr, anchor_idx)
                trail_boost = self.trails.get(edge_key, 0.0)
                b_score = (anchor_sc * 0.42) * min(1.5, (pmi_w / 4.0) + trail_boost)
                bridge_cands.append((nbr, b_score, shared_term))

            bridge_cands.sort(key=lambda x: x[1], reverse=True)
            for nbr, b_sc, shared_term in bridge_cands[: top_k - len(hits)]:
                doc = self.docs[nbr]
                seen.add(nbr)
                hits.append(
                    SearchHit(
                        doc_id=doc.doc_id,
                        title=doc.title,
                        score=round(b_sc, 3),
                        match_type="BRIDGE",
                        reason=f"1-hop via '{shared_term}'",
                        snippet=doc.text[:180].strip(),
                    )
                )

        return hits


def load_folder(folder: str, exts: Tuple[str, ...] = (".md", ".txt")) -> List[Document]:
    docs: List[Document] = []
    for root, _, files in os.walk(folder):
        for fn in sorted(files):
            if not fn.lower().endswith(exts):
                continue
            fp = os.path.join(root, fn)
            try:
                raw = open(fp, "r", encoding="utf-8", errors="ignore").read()
            except Exception:
                continue
            rel = os.path.relpath(fp, folder)
            paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", raw)]
            paras = [p for p in paras if len(p) >= 20]
            if not paras and raw.strip():
                paras = [re.sub(r"\s+", " ", raw).strip()]
            for i, p in enumerate(paras):
                docs.append(Document(doc_id=f"{rel}#{i+1}", title=fn, text=p))
    return docs


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in args
    args = [a for a in args if a != "--json"]
    top_k = 5
    if "--top" in args:
        ti = args.index("--top")
        if ti + 1 < len(args):
            top_k = max(1, int(args[ti + 1]))
            del args[ti : ti + 2]

    if len(args) < 2:
        print('Usage: python physarum.py <notes_folder> "<query>" [--top 5] [--json]')
        return 1

    folder = args[0]
    query = " ".join(args[1:])
    t0 = time.perf_counter()
    docs = load_folder(folder)
    idx = PhysarumIndex()
    idx.build(docs)
    t_idx = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    hits = idx.search(query, top_k=top_k)
    t_q = (time.perf_counter() - t1) * 1000

    if as_json:
        print(
            json.dumps(
                {
                    "docs_indexed": len(docs),
                    "index_ms": round(t_idx, 2),
                    "query_ms": round(t_q, 3),
                    "hits": [h.__dict__ for h in hits],
                },
                indent=2,
            )
        )
    else:
        print(f"Indexed {len(docs)} chunks ({t_idx:.1f} ms) | Query '{query}' ({t_q:.3f} ms) -> {len(hits)} hit(s)\n")
        for h in hits:
            print(f"[{h.match_type:6s} | score={h.score:5.2f} | {h.reason}] {h.doc_id}")
            print(f"  {h.snippet}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
