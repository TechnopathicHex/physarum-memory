#!/usr/bin/env python3
"""
benchmark.py — Reproducible 64-query blind benchmark comparing:
  1. Exact Substring (grep baseline)
  2. Physarum v1 (unweighted trigrams + naive co-occurrence)
  3. Physarum v2 (BM25 + IDF trigrams + short-token Levenshtein + PMI degree-capped 1-hop graph)

Tests a 200-document synthetic corpus with deliberate super-hub pollution
('config', 'notes', 'TODO', 'update', 'status') across 6 blind query categories.
"""

from __future__ import annotations

import re
import sys
import time
from typing import Dict, List, Set, Tuple

from physarum import Document, PhysarumIndex, char_trigrams, tokenize


def build_corpus() -> List[Document]:
    """200 realistic local vault docs: 32 anchor/bridge docs + 168 hub-polluted distractors."""
    hub_footer = " TODO check config notes and status update later."
    docs: List[Document] = [
        # --- Exact & Typo Targets ---
        Document("D01", "physarum_slime_mold.md", "Physarum polycephalum is a brainless slime mold that maps optimal nutrient trails across Tokyo rail stations." + hub_footer),
        Document("D02", "associative_trails.md", "Spreading activation along reinforced nutrient trails lets a local memory engine bridge distant concepts in 1 hop." + hub_footer),
        Document("D03", "relativistic_gold.md", "Gold gets its warm yellow hue from relativistic contraction of its 6s orbital, forged during neutron-star kilonova mergers." + hub_footer),
        Document("D04", "kilonova_spectra.md", "Spectroscopic signatures from kilonova ejecta reveal rapid neutron capture synthesizing heavy lanthanides and platinum." + hub_footer),
        Document("D05", "spider_silk_mechanics.md", "Dragline spider silk combines crystalline beta-sheets with amorphous glycine spirals for extreme tensile toughness." + hub_footer),
        Document("D06", "acoustic_web_tuning.md", "Orb-weaver spiders pluck radial silk strands to measure vibrational tension and localize trapped prey." + hub_footer),
        Document("D07", "hypnagogic_dreaming.md", "Cognitive saturation followed by REM sleep loosens prefrontal filtering so unrelated concepts collide creatively." + hub_footer),
        Document("D08", "card_binary_vm.md", "Shuffled playing-card decks encoded into 8-bit opcodes execute safely inside a 64KB browser sandbox." + hub_footer),
        Document("D09", "karnoffel_history.md", "Karnoffel is a 15th-century Bavarian trick-taking game with asymmetric trump hierarchy and hidden signaling." + hub_footer),
        Document("D10", "mycelium_routing.md", "Underground fungal mycelium networks redistribute phosphorus between birch and fir trees via symbiotic roots." + hub_footer),
        Document("D11", "birch_symbiosis.md", "Carbon isotopes traced through birch roots confirm seasonal nutrient exchange across shaded forest floors." + hub_footer),
        Document("D12", "obsidian_glass_ui.md", "Smoked obsidian translucent panels with crisp hairline specular rims preserve legibility over live shaders." + hub_footer),

        # --- Short Acronym & Technical ID Targets ---
        Document("D13", "sql_vacuum_guide.md", "Run SQL vacuum and analyze weekly to reclaim fragmented b-tree pages and refresh planner statistics." + hub_footer),
        Document("D14", "jwt_rotation.md", "Short-lived JWT bearer tokens paired with rotating refresh cookies prevent session replay attacks." + hub_footer),
        Document("D15", "api_rate_limits.md", "Token-bucket API gateways shed burst traffic cleanly with Retry-After headers and jittered backoff." + hub_footer),
        Document("D16", "dns_resolver_cache.md", "Local stub DNS resolvers cache AAAA records according to upstream TTL values and DNSSEC signatures." + hub_footer),
        Document("D17", "ssh_hardening.md", "Disable password logins in SSH daemon settings and require hardware-backed ed25519 keys." + hub_footer),
        Document("D18", "tls_handshake_notes.md", "TLS 1.3 eliminates an entire round trip by sending key share extensions during the initial ClientHello." + hub_footer),
        Document("D19", "gpu_vram_budget.md", "Quantizing KV cache weights keeps a 12B model comfortably inside a 16GB GPU VRAM envelope." + hub_footer),
        Document("D20", "tcp_congestion_bbr.md", "TCP BBR estimates bottleneck bandwidth and round-trip propagation time instead of waiting for packet loss." + hub_footer),
        Document("D21", "cli_exit_codes.md", "Well-behaved CLI tools write diagnostics to stderr and return non-zero exit codes on validation failure." + hub_footer),
        Document("D22", "usb_pd_negotiation.md", "USB Power Delivery negotiates 20V charging profiles over the CC pin before ramping current." + hub_footer),

        # --- Partial Compound ID Targets ---
        Document("D23", "incident_err_504_gateway.md", "Postmortem for err_504_gateway timeout caused by upstream connection pool exhaustion during deploy." + hub_footer),
        Document("D24", "proj_alpha_09_spec.md", "Architecture blueprint for proj_alpha_09 telemetry ingestion pipeline and zero-copy ring buffer." + hub_footer),
        Document("D25", "patch_v2_881_rollback.md", "Emergency rollback checklist for patch_v2_881 schema migration lock contention." + hub_footer),
        Document("D26", "sensor_node_x42.md", "Calibration offset table for sensor_node_x42 barometric drift in humid coastal enclosures." + hub_footer),
        Document("D27", "shader_pass_sdf_07.md", "Signed distance field raymarcher pass shader_pass_sdf_07 with smooth minimum blending." + hub_footer),
        Document("D28", "audio_dsp_biquad.md", "Second-order biquad low-pass filter coefficients for warm analog synthesizer resonance." + hub_footer),
        Document("D29", "synth_envelope_adsr.md", "Exponential ADSR amplitude envelopes prevent clicking artifacts on polyphonic voice stealing." + hub_footer),
        Document("D30", "wasm_sandbox_limits.md", "Linear memory caps and fuel metering stop untrusted WASM plugins from hanging the host loop." + hub_footer),
        Document("D31", "rust_ffi_safety.md", "Guard every Rust FFI boundary against unwinding panics and validate UTF-8 slices before borrowing." + hub_footer),
        Document("D32", "merkle_snapshot_diff.md", "Content-addressed Merkle trees detect changed directory subtrees without hashing untouched archives." + hub_footer),
    ]

    # Add 168 hub-polluted distractor documents (all share 'config', 'notes', 'TODO', 'status', 'update')
    topics = [
        "garden", "weather", "recipe", "budget", "travel", "cycling", "coffee",
        "woodwork", "camera", "ceramic", "origami", "hiking", "lantern", "compass",
    ]
    for i in range(168):
        t = topics[i % len(topics)]
        docs.append(
            Document(
                f"X{i:03d}",
                f"{t}_log_{i:03d}.md",
                f"Routine {t} journal entry number {i} reviewing weekly checklist items and general reminders." + hub_footer,
            )
        )
    return docs


def search_exact(docs: List[Document], query: str, top_k: int = 5) -> List[str]:
    low = query.strip().lower()
    if not low:
        return []
    return [d.doc_id for d in docs if low in (d.title + " " + d.text).lower()][:top_k]


def search_v1(docs: List[Document], query: str, top_k: int = 5) -> List[str]:
    """Faithful reproduction of v1 (unweighted trigrams + naive un-filtered term co-occurrence)."""
    q_low = query.strip().lower()
    q_toks = [t for t in re.findall(r"[a-z0-9]+", q_low) if len(t) >= 2]
    q_tris = char_trigrams(q_low)
    scored = []
    for d in docs:
        hay = (d.title + " " + d.text).lower()
        sc = 0.0
        if q_low in hay:
            sc += 4.0
        if q_toks:
            sc += 2.5 * (sum(1 for t in q_toks if t in hay) / len(q_toks))
        d_tris = char_trigrams(hay[:600])
        if q_tris:
            ratio = len(q_tris & d_tris) / max(1, len(q_tris))
            if ratio >= 0.22:
                sc += 3.0 * ratio
        if sc >= 1.4:
            scored.append((sc, d))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return []
    out = [d.doc_id for _, d in scored[: top_k - 1]]
    # Naive v1 bridge: shares ANY >=4-char word (gets polluted by 'config'/'notes'/'TODO'!)
    top_terms = set(re.findall(r"[a-z0-9]{4,}", scored[0][1].text.lower()))
    for d in docs:
        if d.doc_id in out:
            continue
        if len(top_terms & set(re.findall(r"[a-z0-9]{4,}", d.text.lower()))) >= 2:
            out.append(d.doc_id)
            if len(out) >= top_k:
                break
    return out


# 64 Blind Queries across 6 categories: (category, query, expected_doc_id_or_None_for_trap)
QUERIES: List[Tuple[str, str, str | None]] = [
    # 1. Exact / Multi-term (10)
    ("exact", "Physarum polycephalum", "D01"),
    ("exact", "relativistic contraction", "D03"),
    ("exact", "dragline spider silk", "D05"),
    ("exact", "hypnagogic dreaming", "D07"),
    ("exact", "Bavarian trick-taking", "D09"),
    ("exact", "smoked obsidian panels", "D12"),
    ("exact", "biquad low-pass filter", "D28"),
    ("exact", "polyphonic voice stealing", "D29"),
    ("exact", "WASM fuel metering", "D30"),
    ("exact", "Merkle directory subtrees", "D32"),

    # 2. Heavy Multi-Character Typos (12)
    ("typo", "physrauum slim mold", "D01"),
    ("typo", "kilonva netron star", "D03"),
    ("typo", "spidr slk beta sheets", "D05"),
    ("typo", "orb weavr vibrtional", "D06"),
    ("typo", "hypngogic rem slep", "D07"),
    ("typo", "karnofl bavrian trump", "D09"),
    ("typo", "mycelum phosporus roots", "D10"),
    ("typo", "obsidan speculr glass", "D12"),
    ("typo", "biqud synth resonnce", "D28"),
    ("typo", "rust ffi unwnding panic", "D31"),
    ("typo", "merkl snapsho hash", "D32"),
    ("typo", "playng card opcdes sandbox", "D08"),

    # 3. Short Acronym / 3-4 Letter Typos (10) — where pure trigrams fail!
    ("short_typo", "sqk vacuum", "D13"),
    ("short_typo", "jtw refresh", "D14"),
    ("short_typo", "aoi rate limits", "D15"),
    ("short_typo", "dnb resolver", "D16"),
    ("short_typo", "ssg ed25519", "D17"),
    ("short_typo", "tlz handshake", "D18"),
    ("short_typo", "gpy vram", "D19"),
    ("short_typo", "tco bbr", "D20"),
    ("short_typo", "clo exit codes", "D21"),
    ("short_typo", "usd charging", "D22"),

    # 4. Partial Compound IDs (10)
    ("partial_id", "err_504_gateway", "D23"),
    ("partial_id", "err_504_gatway", "D23"),
    ("partial_id", "proj_alpha_09", "D24"),
    ("partial_id", "proj_alpa_09", "D24"),
    ("partial_id", "patch_v2_881", "D25"),
    ("partial_id", "sensor_node_x42", "D26"),
    ("partial_id", "sensr_node_x42", "D26"),
    ("partial_id", "shader_pass_sdf_07", "D27"),
    ("partial_id", "sdf_07 raymarcher", "D27"),
    ("partial_id", "x42 barometric", "D26"),

    # 5. 1-Hop Associative Bridges (8) — query matches Doc A, expects Doc B via rare shared concept!
    ("bridge_1hop", "Tokyo rail stations", "D02"),       # D01 -> D02 via 'nutrient'/'trails'
    ("bridge_1hop", "yellow orbital contraction", "D04"), # D03 -> D04 via 'kilonova'
    ("bridge_1hop", "lanthanides platinum", "D03"),       # D04 -> D03 via 'kilonova'
    ("bridge_1hop", "fungal phosphorus", "D11"),          # D10 -> D11 via 'birch'/'roots'
    ("bridge_1hop", "carbon isotopes forest", "D10"),     # D11 -> D10 via 'birch'/'roots'
    ("bridge_1hop", "crystalline beta-sheets", "D06"),    # D05 -> D06 via 'spider'/'silk'
    ("bridge_1hop", "radial vibrational prey", "D05"),    # D06 -> D05 via 'spider'/'silk'
    ("bridge_1hop", "spreading activation 1 hop", "D01"), # D02 -> D01 via 'nutrient'/'trails'

    # 6. Nonsense / Out-of-Domain False-Positive Traps (14) — MUST return 0 hits!
    ("fp_trap", "purple banana laser", None),
    ("fp_trap", "xylophone penguin tornado", None),
    ("fp_trap", "quantum burrito symphony", None),
    ("fp_trap", "velvet submarine broccoli", None),
    ("fp_trap", "flamingo espresso glacier", None),
    ("fp_trap", "zzqxjkv wmbp", None),
    ("fp_trap", "aardvark saxophone volcano", None),
    ("fp_trap", "marshmallow catapult zebra", None),
    ("fp_trap", "cinnamon giraffe megaphone", None),
    ("fp_trap", "accordion jellyfish tundra", None),
    ("fp_trap", "tangerine trampoline walrus", None),
    ("fp_trap", "papaya kaleidoscope moose", None),
    ("fp_trap", "pretzel chameleon comet", None),
    ("fp_trap", "blueberry accordion yak", None),
]


def evaluate():
    docs = build_corpus()
    t0 = time.perf_counter()
    v2 = PhysarumIndex()
    v2.build(docs)
    build_ms = (time.perf_counter() - t0) * 1000

    engines = {
        "Exact Grep": lambda q: search_exact(docs, q, top_k=5),
        "Physarum v1": lambda q: search_v1(docs, q, top_k=5),
        "Physarum v2": lambda q: [h.doc_id for h in v2.search(q, top_k=5)],
    }

    cats = ["exact", "typo", "short_typo", "partial_id", "bridge_1hop", "fp_trap"]
    stats: Dict[str, Dict[str, List[int]]] = {
        name: {c: [0, 0] for c in cats} for name in engines
    }
    latencies: Dict[str, float] = {}

    for name, fn in engines.items():
        t_start = time.perf_counter()
        for cat, q, expected in QUERIES:
            res = fn(q)
            stats[name][cat][1] += 1
            if expected is None:
                if len(res) == 0:
                    stats[name][cat][0] += 1
            else:
                if expected in res:
                    stats[name][cat][0] += 1
        latencies[name] = ((time.perf_counter() - t_start) * 1000) / len(QUERIES)

    print(f"Corpus: {len(docs)} docs (with super-hub noise) | v2 Index Build: {build_ms:.2f} ms | Queries: {len(QUERIES)}\n")
    header = f"{'Category':14s} | {'Exact Grep':12s} | {'Physarum v1':12s} | {'Physarum v2':12s}"
    print(header)
    print("-" * len(header))
    for c in cats:
        row = f"{c:14s}"
        for name in engines:
            ok, tot = stats[name][c]
            row += f" | {ok:2d}/{tot:<2d} ({100*ok/tot:3.0f}%)"
        print(row)
    print("-" * len(header))
    tot_row = f"{'TOTAL SCORE':14s}"
    for name in engines:
        ok = sum(stats[name][c][0] for c in cats)
        tot = sum(stats[name][c][1] for c in cats)
        tot_row += f" | {ok:2d}/{tot:<2d} ({100*ok/tot:3.0f}%)"
    print(tot_row)
    lat_row = f"{'AVG LATENCY':14s}"
    for name in engines:
        lat_row += f" | {latencies[name]:8.3f} ms "
    print(lat_row)

    if "--strict" in sys.argv[1:]:
        print("\n=== Strict v3 Checks (Isolated Short Acronyms + Disjoint Trail Bridging) ===")
        isolated_short = [
            ("sqk", "D13"),
            ("jtw", "D14"),
            ("aoi", "D15"),
            ("dnb", "D16"),
            ("ssg", "D17"),
            ("tlz", "D18"),
            ("gpy", "D19"),
            ("tco", "D20"),
            ("clo", "D21"),
        ]
        iso_ok = 0
        for q, exp in isolated_short:
            hits = [h.doc_id for h in v2.search(q, top_k=5)]
            if exp in hits:
                iso_ok += 1
        print(f"Isolated 3-char acronym typos (no helper word): {iso_ok}/{len(isolated_short)}")

        # Disjoint trail test: D09 (Karnoffel) <-> D30 (WASM sandbox) share zero rare terms
        before = [h.doc_id for h in v2.search("Karnoffel Bavarian", top_k=5)]
        v2.reinforce_trail("D09", "D30", amount=0.9)
        after = [h.doc_id for h in v2.search("Karnoffel Bavarian", top_k=5)]
        trail_ok = ("D30" not in before) and ("D30" in after)
        print(f"Disjoint trail bridge (D09 -> D30): {'PASS' if trail_ok else 'FAIL'}")


if __name__ == "__main__":
    evaluate()
