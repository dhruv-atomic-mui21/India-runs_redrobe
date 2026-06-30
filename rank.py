#!/usr/bin/env python3
"""
rank.py — Main entry point for the Redrob Hackathon ranker.

Produces a submission CSV from candidates.jsonl within the competition constraints:
  ≤ 5 minutes wall-clock | CPU only | No network | ≤ 16 GB RAM

Architecture (all within 5 min):
  1. Load pre-computed artifacts (embeddings.npy, candidate_features.npz, reasoning_cache.json)
  2. Embed the JD with BGE (single forward pass, <1s CPU)
  3. FAISS exact search → top-1000 candidates by semantic similarity
  4. Apply multi-signal scoring to top-1000
  5. Sort, select top-100, format and write CSV

Usage:
  # Standard submission run
  python rank.py --candidates ./candidates.jsonl --out ./submission.csv

  # Preliminary run (top-600, used to identify candidates for reasoning pre-computation)
  python rank.py --candidates ./candidates.jsonl --out ./artifacts/preliminary_ranking.json \\
      --top-n 600 --json-out

  # Run on sample_candidates.json for quick testing
  python rank.py --candidates ./sample_candidates.json --out ./test_submission.csv \\
      --sample-mode
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from ranker.config import (
    WEIGHTS,
    EMBEDDING_MODEL, EMBEDDING_DIM, BGE_QUERY_PREFIX,
    FAISS_TOP_K, TOP_N_OUTPUT, REASONING_CACHE_TOP_N,
    EMBEDDINGS_FILE, CANDIDATE_IDS_FILE, FEATURES_FILE, REASONING_CACHE_FILE,
    REASONING_FALLBACK_TEMPLATE,
)
from ranker.feature_scorer import FEATURE_COLS  # column index order

# Feature column indices (must match 02_extract_features.py)
FEAT_IDX = {col: i for i, col in enumerate(FEATURE_COLS)}


def load_artifacts(artifacts_dir: str = "."):
    """Load all pre-computed artifacts from disk."""
    base = Path(artifacts_dir)

    emb_path    = base / EMBEDDINGS_FILE
    ids_path    = base / CANDIDATE_IDS_FILE
    feat_path   = base / FEATURES_FILE
    reason_path = base / REASONING_CACHE_FILE

    # Validate required artifacts exist
    for p in [emb_path, ids_path, feat_path]:
        if not p.exists():
            print(f"[rank] ERROR: Missing artifact: {p}")
            print("[rank] Run precompute/01_embed_candidates.py and 02_extract_features.py first.")
            sys.exit(1)

    t0 = time.time()
    print(f"[rank] Loading embeddings from {emb_path}...")
    embeddings = np.load(str(emb_path))
    assert embeddings.shape[1] == EMBEDDING_DIM, \
        f"Expected embedding dim={EMBEDDING_DIM}, got {embeddings.shape[1]}"
    print(f"[rank] Loaded embeddings: {embeddings.shape} ({time.time()-t0:.1f}s)")

    t1 = time.time()
    print(f"[rank] Loading candidate IDs...")
    candidate_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    assert len(candidate_ids) == embeddings.shape[0], \
        f"ID count {len(candidate_ids)} ≠ embedding rows {embeddings.shape[0]}"
    print(f"[rank] Loaded {len(candidate_ids):,} candidate IDs ({time.time()-t1:.1f}s)")

    t2 = time.time()
    print(f"[rank] Loading structured features...")
    feat_data = np.load(str(feat_path))
    features  = feat_data["features"]
    assert features.shape[0] == len(candidate_ids), \
        f"Feature rows {features.shape[0]} ≠ candidate count {len(candidate_ids)}"
    print(f"[rank] Loaded features: {features.shape} ({time.time()-t2:.1f}s)")

    # Reasoning cache (optional — ranking proceeds without it)
    reasoning_cache: dict[str, str] = {}
    if reason_path.exists():
        reasoning_cache = json.loads(reason_path.read_text(encoding="utf-8"))
        print(f"[rank] Loaded reasoning cache: {len(reasoning_cache)} entries")
    else:
        print(f"[rank] No reasoning cache found at {reason_path}. Fallback strings will be used.")

    return embeddings, candidate_ids, features, reasoning_cache


def build_jd_document() -> str:
    """
    Build the JD embedding document from the hardcoded JD config.
    This is what the candidate embeddings are compared against.
    """
    from ranker.jd_config import JD_REQUIREMENTS, JD_TEXT
    # Use the full JD text for rich semantic matching
    return JD_TEXT.strip()


def embed_jd(model: SentenceTransformer) -> np.ndarray:
    """Embed the JD with the same model used for candidates. <1 second on CPU."""
    jd_text = build_jd_document()
    # BGE uses a query prefix for asymmetric retrieval (JD is the query)
    jd_with_prefix = BGE_QUERY_PREFIX + jd_text
    embedding = model.encode(
        [jd_with_prefix],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embedding.astype(np.float32)


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Build FAISS IndexFlatIP (exact inner product = cosine similarity when normalized)."""
    print(f"[rank] Building FAISS IndexFlatIP ({embeddings.shape[0]:,} × {embeddings.shape[1]})...")
    t0 = time.time()
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(embeddings)
    print(f"[rank] FAISS index built ({time.time()-t0:.1f}s)")
    return index


def compute_composite_score(
    semantic_score: float,
    features: np.ndarray,
    feat_idx: dict,
    weights: dict,
) -> float:
    """
    Compute the weighted multi-signal composite score.
    Applies salary_mult and honeypot_penalty as multipliers.
    """
    structured = float(features[feat_idx["structured_fit"]])
    skill      = float(features[feat_idx["skill_quality"]])
    avail      = float(features[feat_idx["availability"]])
    credib     = float(features[feat_idx["credibility"]])
    salary_m   = float(features[feat_idx["salary_mult"]])
    hp_penalty = float(features[feat_idx["honeypot_penalty"]])

    base_score = (
        weights["semantic"]       * semantic_score
      + weights["structured_fit"] * structured
      + weights["skill_quality"]  * skill
      + weights["availability"]   * avail
      + weights["credibility"]    * credib
    )

    return base_score * salary_m * hp_penalty


def get_reasoning(
    candidate_id: str,
    candidate_data: dict | None,
    cache: dict[str, str],
    score: float,
) -> str:
    """Return cached LLM reasoning or fallback template string."""
    if candidate_id in cache:
        return cache[candidate_id]

    # Fallback: construct from candidate data if available
    if candidate_data:
        p = candidate_data.get("profile", {})
        skills = candidate_data.get("skills", [])
        req_skill_names = {
            "embeddings", "faiss", "retrieval", "ranking", "python", "nlp",
            "vector database", "elasticsearch", "qdrant", "pinecone", "weaviate",
            "sentence-transformers", "transformers", "pytorch",
        }
        n_req = sum(
            1 for s in skills
            if any(r in s.get("name", "").lower() for r in req_skill_names)
        )
        return REASONING_FALLBACK_TEMPLATE.format(
            title=p.get("current_title", "Unknown"),
            yoe=float(p.get("years_of_experience", 0)),
            company=p.get("current_company", "Unknown"),
            n_req=n_req,
            score=score,
        )

    return f"Score: {score:.4f}. (Reasoning not available for this candidate.)"


def stream_top_k_candidates(candidates_path: str, top_ids: set) -> dict[str, dict]:
    """Stream candidates file once, collect profiles for top-K IDs."""
    collected = {}
    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            cid = c.get("candidate_id", "")
            if cid in top_ids:
                collected[cid] = c
                if len(collected) == len(top_ids):
                    break
    return collected


def main():
    parser = argparse.ArgumentParser(
        description="Redrob Hackathon — Multi-signal candidate ranker",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--candidates",  default="./candidates.jsonl",
                        help="Path to candidates.jsonl")
    parser.add_argument("--out",         default="./submission.csv",
                        help="Output CSV path (or JSON path if --json-out)")
    parser.add_argument("--artifacts",   default=".",
                        help="Directory containing pre-computed artifacts")
    parser.add_argument("--top-n",       type=int, default=TOP_N_OUTPUT,
                        help="Number of candidates to output")
    parser.add_argument("--faiss-k",     type=int, default=FAISS_TOP_K,
                        help="FAISS pre-filter top-K before multi-signal scoring")
    parser.add_argument("--json-out",    action="store_true",
                        help="Output JSON instead of CSV (for preliminary ranking)")
    parser.add_argument("--sample-mode", action="store_true",
                        help="Accept .json input (sample_candidates.json for testing)")
    parser.add_argument("--no-faiss",    action="store_true",
                        help="Skip FAISS and score all candidates (slower, for debugging)")
    args = parser.parse_args()

    wall_start = time.time()

    # -------------------------------------------------------------------------
    # 1. Load pre-computed artifacts
    # -------------------------------------------------------------------------
    embeddings, candidate_ids, features, reasoning_cache = load_artifacts(args.artifacts)
    N = len(candidate_ids)
    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}

    # -------------------------------------------------------------------------
    # 2. Load embedding model (CPU, single forward pass for JD)
    # -------------------------------------------------------------------------
    print(f"\n[rank] Loading embedding model: {EMBEDDING_MODEL} (CPU)...")
    t0 = time.time()
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    model.eval()
    print(f"[rank] Model loaded ({time.time()-t0:.1f}s)")

    # -------------------------------------------------------------------------
    # 3. Embed the JD
    # -------------------------------------------------------------------------
    print("[rank] Embedding JD...")
    t0 = time.time()
    jd_embedding = embed_jd(model)
    print(f"[rank] JD embedded ({time.time()-t0:.2f}s)")

    # -------------------------------------------------------------------------
    # 4. FAISS retrieval → top-K candidates by semantic similarity
    # -------------------------------------------------------------------------
    if args.no_faiss:
        print(f"[rank] --no-faiss: scoring all {N:,} candidates (slow mode)")
        top_k_indices  = np.arange(N)
        top_k_scores   = np.dot(embeddings, jd_embedding.T).flatten()
    else:
        faiss_index    = build_faiss_index(embeddings)
        k              = min(args.faiss_k, N)
        print(f"[rank] FAISS search: top-{k} candidates...")
        t0 = time.time()
        sims, indices  = faiss_index.search(jd_embedding, k)
        top_k_indices  = indices[0]
        top_k_scores   = sims[0]
        print(f"[rank] FAISS retrieved {k} candidates ({time.time()-t0:.2f}s)")

    # -------------------------------------------------------------------------
    # 5. Multi-signal scoring on top-K candidates
    # -------------------------------------------------------------------------
    print(f"[rank] Multi-signal scoring {len(top_k_indices)} candidates...")
    t0 = time.time()

    results = []
    for local_idx, sem_score in zip(top_k_indices, top_k_scores):
        if local_idx < 0 or local_idx >= N:
            continue

        cid   = candidate_ids[local_idx]
        feats = features[local_idx]

        score = compute_composite_score(
            semantic_score=float(sem_score),
            features=feats,
            feat_idx=FEAT_IDX,
            weights=WEIGHTS,
        )
        results.append((cid, score))

    print(f"[rank] Scoring done ({time.time()-t0:.2f}s)")

    # -------------------------------------------------------------------------
    # 6. Sort descending by score; deterministic tie-break by candidate_id asc
    # -------------------------------------------------------------------------
    results.sort(key=lambda x: (-x[1], x[0]))
    top_results = results[:args.top_n]

    # -------------------------------------------------------------------------
    # 7. Load candidate profiles for reasoning (only for top-N)
    # -------------------------------------------------------------------------
    top_ids_set = {cid for cid, _ in top_results}
    print(f"[rank] Loading profiles for top-{args.top_n} candidates for reasoning...")
    t0 = time.time()

    # Only stream the file if any IDs are missing from reasoning cache
    missing_from_cache = top_ids_set - set(reasoning_cache.keys())
    if missing_from_cache:
        candidates_path = args.candidates
        if args.sample_mode and candidates_path.endswith(".jsonl"):
            candidates_path = candidates_path.replace(".jsonl", ".json")
        top_profiles = stream_top_k_candidates(candidates_path, missing_from_cache)
    else:
        top_profiles = {}
    print(f"[rank] Profile loading done ({time.time()-t0:.1f}s)")

    # -------------------------------------------------------------------------
    # 8. Build output rows
    # -------------------------------------------------------------------------
    output_rows = []
    for rank_pos, (cid, score) in enumerate(top_results, start=1):
        reasoning = get_reasoning(
            cid,
            top_profiles.get(cid),
            reasoning_cache,
            score,
        )
        output_rows.append({
            "candidate_id": cid,
            "rank": rank_pos,
            "score": round(score, 6),
            "reasoning": reasoning,
        })

    # -------------------------------------------------------------------------
    # 9. Write output
    # -------------------------------------------------------------------------
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.json_out:
        out_path.write_text(
            json.dumps(output_rows, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        print(f"\n[rank] JSON output -> {out_path}")
    else:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
            writer.writeheader()
            writer.writerows(output_rows)
        print(f"\n[rank] CSV output -> {out_path}")

    # -------------------------------------------------------------------------
    # 10. Summary
    # -------------------------------------------------------------------------
    wall_elapsed = time.time() - wall_start
    print(f"\n{'='*60}")
    print(f"  Candidates ranked:    {N:,}")
    print(f"  Top-N output:         {args.top_n}")
    print(f"  Wall time:            {wall_elapsed:.1f}s ({wall_elapsed/60:.1f} min)")
    print(f"  Top score:            {top_results[0][1]:.4f}")
    print(f"  Bottom score (#{args.top_n}): {top_results[-1][1]:.4f}")
    print(f"  Constraint check:     {'[PASS]' if wall_elapsed < 300 else '[OVER 5 MIN]'}")
    print(f"{'='*60}")

    # Print top-10 for sanity check
    print("\n[rank] Top-10 preview:")
    for r in output_rows[:10]:
        print(f"  #{r['rank']:3d}  {r['candidate_id']}  score={r['score']:.4f}  "
              f"reasoning={r['reasoning'][:80]}...")

    if wall_elapsed > 300:
        print("\n[WARNING]: Ranking exceeded 5-minute limit! Check your artifacts.")
        sys.exit(1)


if __name__ == "__main__":
    main()
