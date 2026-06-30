#!/usr/bin/env python3
"""
01_embed_candidates.py — Pre-computation Step 1.

Embeds all 100K candidates using BAAI/bge-base-en-v1.5 on GPU.
Saves:
  artifacts/embeddings.npy      — float32 matrix [N × 768]
  artifacts/candidate_ids.json  — ordered list of CAND_IDs (index = row)

Runtime: ~15-45 min on RTX 4050 (GPU), or ~3-4 hours CPU.
This script ONLY runs during pre-computation — NOT during the ranking step.

Usage:
  python precompute/01_embed_candidates.py \\
      --candidates ./candidates.jsonl \\
      --out-dir    ./artifacts \\
      [--batch-size 256] [--device cuda] [--resume]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# --- Insert project root into path ---
sys.path.insert(0, str(Path(__file__).parent.parent))
from ranker.config import EMBEDDING_MODEL, EMBEDDING_DIM, BGE_QUERY_PREFIX


def build_candidate_document(c: dict) -> str:
    """
    Composite text representation for embedding.
    Includes headline, summary, and full career descriptions.
    Does NOT just embed the skills list — that is the keyword-stuffer trap.
    """
    profile = c.get("profile", {})
    parts = [
        profile.get("headline", ""),
        profile.get("summary", ""),
    ]

    for role in c.get("career_history", []):
        title   = role.get("title", "")
        company = role.get("company", "")
        industry = role.get("industry", "")
        desc    = role.get("description", "")
        parts.append(f"{title} at {company} ({industry}): {desc}")

    # Include skill names (normalized) for soft semantic signal
    skill_names = [s.get("name", "") for s in c.get("skills", [])]
    if skill_names:
        parts.append("Skills: " + ", ".join(skill_names))

    # Include education
    for edu in c.get("education", []):
        field   = edu.get("field_of_study", "")
        degree  = edu.get("degree", "")
        inst    = edu.get("institution", "")
        parts.append(f"{degree} in {field} from {inst}")

    combined = " ".join(p.strip() for p in parts if p.strip())
    return combined[:2048]  # Truncate to model's practical limit


def stream_candidates(path: str, batch_size: int):
    """Yield batches of (candidate_id, document_text) pairs."""
    batch_ids, batch_texts = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            cid  = c.get("candidate_id", "")
            text = build_candidate_document(c)
            batch_ids.append(cid)
            batch_texts.append(text)
            if len(batch_ids) == batch_size:
                yield batch_ids, batch_texts
                batch_ids, batch_texts = [], []
    if batch_ids:
        yield batch_ids, batch_texts


def main():
    parser = argparse.ArgumentParser(description="Embed candidates with BGE model")
    parser.add_argument("--candidates",  default="./candidates.jsonl",
                        help="Path to candidates.jsonl (default: ./candidates.jsonl)")
    parser.add_argument("--out-dir",     default="./artifacts",
                        help="Output directory for embeddings and IDs")
    parser.add_argument("--batch-size",  type=int, default=256,
                        help="Embedding batch size (default: 256; reduce if OOM)")
    parser.add_argument("--device",      default="auto",
                        choices=["auto", "cuda", "mps", "cpu"],
                        help="Compute device (default: auto)")
    parser.add_argument("--resume",      action="store_true",
                        help="Resume from checkpoint if interrupted")
    args = parser.parse_args()

    # Resolve device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    print(f"[embed] Using device: {device}")

    out_dir     = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path    = out_dir / "embeddings.npy"
    ids_path    = out_dir / "candidate_ids.json"
    ckpt_emb    = out_dir / "embeddings_partial.npy"
    ckpt_ids    = out_dir / "candidate_ids_partial.json"

    # Resume checkpoint
    start_idx = 0
    all_ids   = []
    all_embs  = []
    if args.resume and ckpt_emb.exists() and ckpt_ids.exists():
        print("[embed] Resuming from checkpoint...")
        all_ids  = json.loads(ckpt_ids.read_text(encoding="utf-8"))
        all_embs = [np.load(str(ckpt_emb))]
        start_idx = len(all_ids)
        print(f"[embed] Checkpoint has {start_idx} candidates already embedded.")

    # Load model
    print(f"[embed] Loading model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL, device=device)
    model.eval()

    # Count total lines for progress bar
    print("[embed] Counting candidates...")
    total = sum(1 for _ in open(args.candidates, "r", encoding="utf-8") if _.strip())
    print(f"[embed] Total candidates: {total:,}")

    cands_path = args.candidates
    batch_size = args.batch_size

    t0 = time.time()
    skipped = 0
    batch_count = 0

    with tqdm(total=total, unit="cand", desc="Embedding") as pbar:
        for batch_ids, batch_texts in stream_candidates(cands_path, batch_size):
            # Skip already-processed batches when resuming
            if skipped < start_idx:
                to_skip = min(len(batch_ids), start_idx - skipped)
                skipped += to_skip
                pbar.update(to_skip)
                if skipped < start_idx:
                    continue
                # Partial batch: trim what was already processed
                batch_ids  = batch_ids[to_skip:]
                batch_texts = batch_texts[to_skip:]
                if not batch_ids:
                    continue

            # Embed batch
            with torch.no_grad():
                embeddings = model.encode(
                    batch_texts,
                    batch_size=batch_size,
                    normalize_embeddings=True,  # For cosine similarity via dot product
                    show_progress_bar=False,
                    device=device,
                )

            all_ids.extend(batch_ids)
            all_embs.append(embeddings.astype(np.float32))
            pbar.update(len(batch_ids))
            batch_count += 1

            # Save checkpoint every 50 batches (~12,800 candidates at batch=256)
            if batch_count % 50 == 0:
                np.save(str(ckpt_emb), np.vstack(all_embs))
                ckpt_ids.write_text(json.dumps(all_ids), encoding="utf-8")

    # Save final artifacts
    final_embeddings = np.vstack(all_embs)
    print(f"\n[embed] Final shape: {final_embeddings.shape}")
    assert final_embeddings.shape[1] == EMBEDDING_DIM, \
        f"Expected dim={EMBEDDING_DIM}, got {final_embeddings.shape[1]}"

    np.save(str(emb_path), final_embeddings)
    ids_path.write_text(json.dumps(all_ids, ensure_ascii=False), encoding="utf-8")

    # Clean up checkpoints
    if ckpt_emb.exists():
        ckpt_emb.unlink()
    if ckpt_ids.exists():
        ckpt_ids.unlink()

    elapsed = time.time() - t0
    print(f"[embed] Done in {elapsed/60:.1f} min.")
    print(f"[embed] embeddings.npy  → {emb_path}  ({final_embeddings.nbytes / 1e6:.0f} MB)")
    print(f"[embed] candidate_ids.json → {ids_path}")


if __name__ == "__main__":
    main()
