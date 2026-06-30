#!/usr/bin/env python3
"""
02_extract_features.py — Pre-computation Step 2.

Streams all 100K candidates and computes structured features for each:
  - structured_fit_score
  - skill_quality_score
  - availability_score
  - credibility_score
  - salary_fit_multiplier
  - honeypot_penalty

Saves:
  artifacts/candidate_features.npz — structured float32 feature matrix [N × 6]
    Row order matches artifacts/candidate_ids.json

This runs entirely on CPU, no GPU or network needed.
Runtime: ~5-10 min for 100K candidates.

Usage:
  python precompute/02_extract_features.py \\
      --candidates ./candidates.jsonl \\
      --ids        ./artifacts/candidate_ids.json \\
      --out        ./artifacts/candidate_features.npz
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from ranker.feature_scorer import extract_all_features
from ranker.honeypot import compute_honeypot_penalty

# Feature column names (order matters — must match rank.py)
FEATURE_COLS = [
    "structured_fit",
    "skill_quality",
    "availability",
    "credibility",
    "salary_mult",
    "honeypot_penalty",
]


def stream_candidates(path: str, batch_size: int = 512):
    """Yield batches of (candidate_id, candidate_dict)."""
    batch = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            batch.append(c)
            if len(batch) == batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def main():
    parser = argparse.ArgumentParser(description="Extract structured features for all candidates")
    parser.add_argument("--candidates", default="./candidates.jsonl",
                        help="Path to candidates.jsonl")
    parser.add_argument("--ids",        default="./artifacts/candidate_ids.json",
                        help="Path to candidate_ids.json (from step 01)")
    parser.add_argument("--out",        default="./artifacts/candidate_features.npz",
                        help="Output .npz file path")
    args = parser.parse_args()

    ids_path = Path(args.ids)
    if not ids_path.exists():
        print(f"[features] ERROR: {ids_path} not found. Run 01_embed_candidates.py first.")
        sys.exit(1)

    print(f"[features] Loading candidate ID index from {ids_path}")
    id_list   = json.loads(ids_path.read_text(encoding="utf-8"))
    id_to_idx = {cid: i for i, cid in enumerate(id_list)}
    N = len(id_list)
    print(f"[features] Total candidates to process: {N:,}")

    # Pre-allocate feature matrix (N × num_features)
    feature_matrix = np.zeros((N, len(FEATURE_COLS)), dtype=np.float32)
    # Track which rows were filled (to detect missing candidates)
    filled = np.zeros(N, dtype=bool)

    total_lines = sum(1 for _ in open(args.candidates, "r", encoding="utf-8") if _.strip())

    with tqdm(total=total_lines, unit="cand", desc="Extracting features") as pbar:
        for batch in stream_candidates(args.candidates):
            for c in batch:
                cid = c.get("candidate_id", "")
                idx = id_to_idx.get(cid)
                if idx is None:
                    # Candidate not in ID list (shouldn't happen)
                    pbar.update(1)
                    continue

                feats         = extract_all_features(c)
                hp_penalty    = compute_honeypot_penalty(c)

                feature_matrix[idx] = [
                    feats["structured_fit"],
                    feats["skill_quality"],
                    feats["availability"],
                    feats["credibility"],
                    feats["salary_mult"],
                    hp_penalty,
                ]
                filled[idx] = True
                pbar.update(1)

    missing = int(np.sum(~filled))
    if missing > 0:
        print(f"[features] WARNING: {missing} candidates in ID list had no data in JSONL.")

    print(f"\n[features] Feature matrix shape: {feature_matrix.shape}")
    print(f"[features] Feature columns: {FEATURE_COLS}")

    # Print per-feature stats for sanity check
    print("\n[features] Feature statistics:")
    for i, col in enumerate(FEATURE_COLS):
        col_data = feature_matrix[:, i]
        print(f"  {col:20s}  min={col_data.min():.3f}  max={col_data.max():.3f}  "
              f"mean={col_data.mean():.3f}  std={col_data.std():.3f}")

    # Count honeypots detected
    n_honeypots = int(np.sum(feature_matrix[:, FEATURE_COLS.index("honeypot_penalty")] == 0.0))
    print(f"\n[features] Definite honeypots detected (penalty=0.0): {n_honeypots}")

    # Save
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), features=feature_matrix, cols=np.array(FEATURE_COLS))
    print(f"[features] Saved -> {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
