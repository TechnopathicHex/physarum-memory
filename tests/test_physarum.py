#!/usr/bin/env python3
"""Unit & regression tests for physarum.py (v3)."""

from __future__ import annotations

import os
import tempfile
import unittest
import zipfile

from physarum import (
    Document,
    PhysarumIndex,
    chunk_lean,
    chunk_markdown,
    chunk_rust,
    chunk_structured_data,
    load_folder,
    load_or_build_folder,
    tokenize,
)


class TestTokenizerAndSyntaxFiltering(unittest.TestCase):
    def test_code_aware_tokenization_splits_snake_and_camel(self) -> None:
        toks = tokenize("kelvinMandelLift6_dipRotation3 PathionQ88 skew_triad_swap_neg")
        for expected in (
            "kelvinmandellift6_diprotation3",
            "kelvin",
            "mandel",
            "lift6",
            "lift",
            "dip",
            "rotation3",
            "rotation",
            "pathionq88",
            "pathion",
            "q88",
            "skew_triad_swap_neg",
            "skew",
            "triad",
            "swap",
            "neg",
        ):
            self.assertIn(expected, toks)

    def test_graph_stopwords_searchable_but_do_not_bridge(self) -> None:
        docs = [
            Document("a", "alpha.lean", "theorem foo_alpha := by simp; ring; linarith; exact alpha_unique"),
            Document("b", "beta.lean", "theorem bar_beta := by simp; ring; linarith; exact beta_unique"),
            Document("c", "gamma.lean", "lemma baz_gamma := by simp; ring; linarith; exact gamma_unique"),
            Document("d", "delta.lean", "def qux_delta := by simp; ring; linarith; exact delta_unique"),
            Document("e", "eps.lean", "def eps_fn := by simp; ring; linarith; exact eps_unique"),
            Document("f", "zeta.lean", "def zeta_fn := by simp; ring; linarith; exact zeta_unique"),
            Document("g", "eta.lean", "def eta_fn := by simp; ring; linarith; exact eta_unique"),
            Document("h", "theta.lean", "def theta_fn := by simp; ring; linarith; exact theta_unique"),
            Document("i", "iota.lean", "def iota_fn := by simp; ring; linarith; exact iota_unique"),
            Document("j", "kappa.lean", "def kappa_fn := by simp; ring; linarith; exact kappa_unique"),
            Document("k", "lambda.lean", "def lambda_fn := by simp; ring; linarith; exact lambda_unique"),
        ]
        idx = PhysarumIndex()
        idx.build(docs)
        # 'theorem' is still searchable via BM25
        hits = idx.search("theorem foo_alpha", top_k=3, enable_bridges=False)
        self.assertTrue(any(h.doc_id == "a" for h in hits))
        # Syntax words alone ('theorem', 'simp', 'ring', 'linarith') must NOT form graph bridges
        self.assertEqual(idx.graph.get(0, []), [])


class TestCoreBugfixes(unittest.TestCase):
    def test_reinforce_trail_bridges_lexically_disjoint_docs(self) -> None:
        docs = [
            Document("lean_thm", "TriadCore.lean", "Beltrami helicity Lorentz vanishing proof.", {"file": "TriadCore.lean"}),
            Document("rust_impl", "simd.rs", "AVX2 fixed-point accumulator kernel.", {"file": "simd.rs"}),
            Document("other1", "misc1.md", "Gardening notes about tomatoes and basil.", {"file": "misc1.md"}),
            Document("other2", "misc2.md", "Coffee roasting temperature curve chart.", {"file": "misc2.md"}),
        ]
        idx = PhysarumIndex()
        idx.build(docs)
        # Before reinforcement, no bridge exists between lean_thm and rust_impl
        before = [h.doc_id for h in idx.search("Beltrami helicity", top_k=3)]
        self.assertIn("lean_thm", before)
        self.assertNotIn("rust_impl", before)

        # Reinforce disjoint pair -> now 1-hop bridge MUST surface rust_impl!
        self.assertTrue(idx.reinforce_trail("lean_thm", "rust_impl", amount=0.8))
        after = idx.search("Beltrami helicity", top_k=3)
        bridge_hits = [h for h in after if h.doc_id == "rust_impl"]
        self.assertEqual(len(bridge_hits), 1)
        self.assertEqual(bridge_hits[0].match_type, "BRIDGE")
        self.assertIn("trail", bridge_hits[0].reason)

    def test_best_term_picks_rarest_shared_concept(self) -> None:
        # 20 docs so 'commonshared' (df=4, lower PMI) and 'rareconcept' (df=2, higher PMI) both qualify
        docs = [
            Document("d0", "d0.md", "commonshared rareconcept anchoralpha"),
            Document("d1", "d1.md", "commonshared rareconcept targetbeta"),
            Document("d2", "d2.md", "commonshared unrelatedgamma"),
            Document("d3", "d3.md", "commonshared unrelateddelta"),
        ] + [Document(f"x{i}", f"x{i}.md", f"filler topic number {i} zebra{i}") for i in range(20)]
        idx = PhysarumIndex()
        idx.build(docs)
        nbrs = idx.graph.get(0, [])
        d1_edges = [e for e in nbrs if e[0] == 1]
        self.assertEqual(len(d1_edges), 1)
        # Must pick 'rareconcept' (df=2) over 'commonshared' (df=4) regardless of insertion order
        self.assertEqual(d1_edges[0][2], "rareconcept")

    def test_two_char_levenshtein_does_not_explode(self) -> None:
        docs = [
            Document("d0", "d0.md", "alpha beta gamma delta"),
            Document("d1", "d1.md", "in at on of by"),
        ]
        idx = PhysarumIndex()
        idx.build(docs)
        # 2-char token 'xz' should not fuzzy-match unrelated 2-3 char tokens
        self.assertEqual(idx.search("xz", top_k=5), [])

    def test_isolated_short_acronym_typo_recovery(self) -> None:
        docs = [
            Document("sql", "sql.md", "Relational SQL query planner vacuum statistics."),
            Document("jwt", "jwt.md", "Rotating JWT bearer tokens prevent replay attacks."),
            Document("ssh", "ssh.md", "Hardware ed25519 SSH authentication daemon."),
        ] + [Document(f"n{i}", f"n{i}.md", f"Distractor entry {i} weather forecast") for i in range(15)]
        idx = PhysarumIndex()
        idx.build(docs)
        # Isolated single-word typo queries (no helper words!)
        self.assertEqual(idx.search("sqk", top_k=3)[0].doc_id, "sql")
        self.assertEqual(idx.search("jtw", top_k=3)[0].doc_id, "jwt")
        self.assertEqual(idx.search("ssg", top_k=3)[0].doc_id, "ssh")

    def test_trigram_indexing_beyond_800_chars(self) -> None:
        padding = "filler word sequence " * 60  # > 1200 chars
        docs = [
            Document("long1", "long.md", padding + " supercalifragilistic beltrami_helicity_invariant."),
            Document("other", "other.md", "completely unrelated short note about cooking."),
        ]
        idx = PhysarumIndex()
        idx.build(docs)
        hits = idx.search("beltrmi helcity invarint", top_k=3)
        self.assertTrue(any(h.doc_id == "long1" for h in hits))


class TestChunkersAndPersistence(unittest.TestCase):
    def test_chunk_lean_attaches_docstring_and_line_numbers(self) -> None:
        lean_src = """import Mathlib.Tactic.Ring

/-!
# Demo Module
Overview of skew-symmetric triads.
-/

/-- Pointwise orthogonality of the bilinear triad operator. -/
theorem triad_orth (x : Nat) : x = x := by
  rfl

/-- Second helper definition for shell energy. -/
def shellEnergy (x : Nat) : Nat :=
  x * x
"""
        chunks = chunk_lean(lean_src, "Demo.lean", "Demo.lean")
        titles = [c.title for c in chunks]
        self.assertTrue(any("module doc" in t for t in titles))
        thm_chunks = [c for c in chunks if "theorem triad_orth" in c.title]
        self.assertEqual(len(thm_chunks), 1)
        self.assertIn("Pointwise orthogonality", thm_chunks[0].text)
        self.assertEqual(thm_chunks[0].meta["lang"], "lean")
        self.assertEqual(thm_chunks[0].meta["symbol"], "triad_orth")

    def test_chunk_rust_splits_impl_methods_with_docs(self) -> None:
        rust_src = """//! 32D Cayley-Dickson Pathion algebra kernel.

/// Cache-line-aligned Pathion struct.
#[repr(C, align(64))]
pub struct PathionQ88 {
    pub lanes: [i16; 32],
}

impl PathionQ88 {
    /// Cayley-Dickson conjugate with saturating negation.
    #[inline(always)]
    pub const fn conj_saturating(self) -> Self {
        self
    }

    /// Exact squared Euclidean norm in raw Q16.16 units.
    pub fn norm_sq_raw(&self) -> i64 {
        0
    }
}
"""
        chunks = chunk_rust(rust_src, "pathion.rs", "pathion.rs")
        titles = [c.title for c in chunks]
        self.assertTrue(any("module doc" in t for t in titles))
        self.assertTrue(any("struct PathionQ88" in t for t in titles))
        conj = [c for c in chunks if "fn conj_saturating" in c.title]
        self.assertEqual(len(conj), 1)
        self.assertIn("Cayley-Dickson conjugate", conj[0].text)

    def test_chunk_markdown_and_structured_data(self) -> None:
        md = "# Top\n\n## Alpha\nDetails about spectral zeta zeros and adelic analysis.\n\n## Beta\nMore notes on prime gaps."
        md_chunks = chunk_markdown(md, "notes.md", "notes.md")
        self.assertTrue(any("Top > Alpha" in c.title for c in md_chunks))

        j = '{"kernel": {"name": "pathion_q88", "lanes": 32}, "budget": {"max_ms": 0.5}}'
        j_chunks = chunk_structured_data(j, "cfg.json", "cfg.json", ".json")
        self.assertTrue(any("cfg.json :: kernel" == c.title for c in j_chunks))

    def test_load_folder_prunes_build_dirs_and_reads_docx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Create valid files + junk build dirs that MUST be skipped
            os.makedirs(os.path.join(tmp, ".lake", "packages"), exist_ok=True)
            os.makedirs(os.path.join(tmp, "target", "debug"), exist_ok=True)
            os.makedirs(os.path.join(tmp, "target_custom"), exist_ok=True)
            os.makedirs(os.path.join(tmp, "src"), exist_ok=True)

            with open(os.path.join(tmp, ".lake", "packages", "junk.lean"), "w", encoding="utf-8") as f:
                f.write("theorem should_never_be_indexed : True := trivial\n")
            with open(os.path.join(tmp, "target", "debug", "junk.rs"), "w", encoding="utf-8") as f:
                f.write("pub fn should_never_be_indexed() {}\n")
            with open(os.path.join(tmp, "target_custom", "junk2.rs"), "w", encoding="utf-8") as f:
                f.write("pub fn should_also_be_skipped() {}\n")
            with open(os.path.join(tmp, "package-lock.json"), "w", encoding="utf-8") as f:
                f.write('{"lockfileVersion": 3, "packages": {"ignored": true}}')

            with open(os.path.join(tmp, "src", "core.lean"), "w", encoding="utf-8") as f:
                f.write("/-- Real theorem on kilonova ejecta. -/\ntheorem kilonova_real : True := trivial\n")

            # Create a real minimal .docx file
            docx_path = os.path.join(tmp, "notes.docx")
            doc_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:t>Quaternion and octonion multiplication notes inside docx.</w:t></w:r></w:p></w:body>"
                "</w:document>"
            )
            with zipfile.ZipFile(docx_path, "w") as zf:
                zf.writestr("word/document.xml", doc_xml)

            docs = load_folder(tmp)
            files = {d.meta["file"] for d in docs}
            self.assertIn("src/core.lean", files)
            self.assertIn("notes.docx", files)
            self.assertFalse(any("junk" in f or "package-lock" in f for f in files))

            # Verify persistence + trail carry-over across cache reload
            cache_file = os.path.join(tmp, "cache.json.gz")
            idx1, from_cache1 = load_or_build_folder(tmp, cache_path=cache_file)
            self.assertFalse(from_cache1)
            lean_id = next(d.doc_id for d in idx1.docs if d.meta["file"] == "src/core.lean")
            docx_id = next(d.doc_id for d in idx1.docs if d.meta["file"] == "notes.docx")
            self.assertTrue(idx1.reinforce_trail(lean_id, docx_id, amount=0.9))
            idx1.save(cache_file, manifest={
                rel: [os.stat(os.path.join(tmp, rel)).st_mtime_ns, os.stat(os.path.join(tmp, rel)).st_size]
                for rel in files
            })

            idx2, from_cache2 = load_or_build_folder(tmp, cache_path=cache_file)
            self.assertTrue(from_cache2)
            hits = idx2.search("kilonova_real", top_k=3)
            self.assertTrue(any(h.doc_id == docx_id and h.match_type == "BRIDGE" for h in hits))


if __name__ == "__main__":
    unittest.main()
