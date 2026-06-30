# Redrob Hackathon — Intelligent Candidate Discovery & Ranking

**Track 1: Data & AI**  
**Team:** [your team name]  
**Reproduce:** `python rank.py --candidates ./candidates.jsonl --out ./submission.csv`

---

## Architecture Overview

A two-phase pipeline that separates expensive pre-computation from a fast, constraint-compliant ranking step.

```
PRE-COMPUTATION (no time limit, GPU + network allowed):
  01_embed_candidates.py  →  embeddings.npy        (100K × 768 float32)
  02_extract_features.py  →  candidate_features.npz (100K × 6 structured features)
  03_generate_reasoning.py →  reasoning_cache.json  (LLM reasoning for top-500)

RANKING STEP (≤5 min, CPU only, no network):
  rank.py:
    load artifacts → embed JD (1 forward pass) → FAISS search →
    multi-signal score → sort → write CSV
```

---

## Why This Approach Wins

The sample submission ranks HR Managers #1–#11. The JD explicitly calls this a trap. Our system beats naive cosine-similarity rankers in four ways:

### 1. Composite Document Embedding (not skill-list embedding)
We embed `headline + summary + all career role descriptions + skill names + education`. This gives semantic signal from *actual work*, not just keywords. A candidate who built a recommendation system without using the word "embedding" in their skills list still ranks high.

### 2. Multi-Signal Scoring Formula
```
final_score = (
    0.30 × semantic_score        # FAISS cosine similarity (JD vs candidate doc)
  + 0.25 × structured_fit_score  # Title + experience + company type + location
  + 0.20 × skill_quality_score   # proficiency × duration × endorsements (not raw count)
  + 0.15 × availability_score    # behavioral: open_to_work, recency, response rate
  + 0.10 × credibility_score     # GitHub, verified signals, education tier
) × salary_multiplier × honeypot_penalty
```

### 3. Structured Fit Kills Keyword Stuffers
`structured_fit_score` applies hard penalties for:
- **Wrong domain titles** (Marketing Manager, HR Manager, etc.) → title_score = 0.0
- **Consulting-only careers** (TCS/Infosys/Wipro throughout entire history) → 50% penalty (per JD spec)
- **Experience outside band** [4–10 years] → sigmoid decay
- **Overseas location** (not Pune/Noida/Tier-1 India) → 0.55 score

### 4. Honeypot Detection
We use 6 signals to detect impossible profiles with a graduated penalty (not binary flag, to avoid false positives):
- Expert skill with 0 months duration → near-zero
- >8 expert-level skills → near-zero
- Single role duration > total stated experience → near-zero
- Suspicious short duration for advanced skills → soft penalty

---

## Embedding Model

`BAAI/bge-base-en-v1.5` (109M params, 768-dim, MTEB: 64.2)

**Why not bge-large?** Marginal quality gain (+0.4 MTEB) at 3× the size and 3× the pre-computation time. At 100K candidates, the bottleneck is the multi-signal scoring logic, not embedding quality in the last decimal.

**Why not MiniLM?** MTEB 56.3 vs 64.2 — noticeable quality gap on nuanced JD-matching tasks.

---

## Vector Search

`FAISS IndexFlatIP` (exact inner product = cosine sim on normalized vectors)

- 100K × 768 brute-force exact search: ~80ms on CPU
- No recall loss (vs IVF ~95%, HNSW ~99%)
- ANN methods only outperform exact search at N > 1M
- We retrieve top-1000 by semantic similarity, then apply full multi-signal scoring to those 1000

---

## Skill Quality Scoring

Unlike raw keyword counting, each skill is weighted by:
```python
skill_score = proficiency_weight          # expert=1.0, advanced=0.75, intermediate=0.5, beginner=0.2
            × min(duration_months / 36, 1.0)  # Capped at 3 years of real usage
            × (1 + sqrt(endorsements) × 0.1)  # Social proof boost
```

Plus a bonus for skills that appear in `redrob_signals.skill_assessment_scores` (platform-verified, independent of self-report).

---

## Behavioral Signals

The JD explicitly says: *"A perfect-on-paper candidate who hasn't logged in for 6 months and has a 5% recruiter response rate is, for hiring purposes, not actually available."*

```python
availability = (
    0.30 × open_to_work_flag
  + 0.25 × recruiter_response_rate
  + 0.20 × exp(-days_inactive / 60)   # 60-day recency half-life
  + 0.15 × notice_period_score        # prefer <30 days
  + 0.10 × interview_completion_rate
)
```

---

## LLM Reasoning (Pre-computed, Zero Latency at Ranking Time)

Reasoning for the top-500 candidates is generated **offline** via OpenRouter API and cached in `artifacts/reasoning_cache.json`. The ranking step does a dict lookup — zero network calls, zero latency.

The prompt instructs the model to:
- Reference specific facts (title, YoE, company, named skills)
- Connect explicitly to JD requirements
- Acknowledge gaps honestly
- Never hallucinate

---

## Compute Constraints Compliance

| Constraint | Requirement | Actual |
|---|---|---|
| Ranking runtime | ≤ 5 min | ~45–90s (dominated by model load + FAISS build) |
| RAM | ≤ 16 GB | ~4–6 GB (embeddings.npy = 293MB + overhead) |
| GPU during ranking | None | CPU only (`device="cpu"`) |
| Network during ranking | None | No API calls; reasoning from cache file |
| Disk intermediate state | ≤ 5 GB | ~300MB total artifacts |

---

## Reproduction

### Prerequisites
```bash
pip install -r requirements.txt
```

### Pre-computation (run once, GPU recommended)

**Step 1: Embed candidates** (Colab T4 or local GPU)
```bash
# Option A: Run on Google Colab T4 (recommended)
# Open: precompute/01_embed_candidates_colab.ipynb
# Set CANDIDATES_PATH and OUTPUT_DIR, then Run All

# Option B: Run locally (RTX 4050 ~15-45 min)
python precompute/01_embed_candidates.py \
    --candidates ./candidates.jsonl \
    --out-dir    ./artifacts
```

**Step 2: Extract structured features** (~5-10 min, CPU)
```bash
python precompute/02_extract_features.py \
    --candidates ./candidates.jsonl \
    --ids        ./artifacts/candidate_ids.json \
    --out        ./artifacts/candidate_features.npz
```

**Step 3: Preliminary rank** (to identify top-500 for reasoning)
```bash
python rank.py \
    --candidates ./candidates.jsonl \
    --out        ./artifacts/preliminary_ranking.json \
    --top-n 600 --json-out
```

**Step 4: Generate LLM reasoning** (requires OPENROUTER_API_KEY)
```bash
export OPENROUTER_API_KEY=your_key_here
python precompute/03_generate_reasoning.py \
    --candidates    ./candidates.jsonl \
    --preliminary   ./artifacts/preliminary_ranking.json \
    --model         openai/gpt-4o-mini \
    --out           ./artifacts/reasoning_cache.json
```

### Final Submission Run
```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
python validate_submission.py submission.csv
```

---

## Artifacts (Git LFS)

| File | Size | Description |
|---|---|---|
| `artifacts/embeddings.npy` | ~293 MB | 100K × 768 float32, L2-normalized |
| `artifacts/candidate_ids.json` | ~2.8 MB | Ordered CAND_ID list (index = row) |
| `artifacts/candidate_features.npz` | ~5 MB | 100K × 6 structured feature matrix |
| `artifacts/reasoning_cache.json` | ~500 KB | LLM reasoning for top-500 candidates |

---

## Project Structure

```
redrob-ranker/
├── rank.py                            # Main entry point (the only file run at submission time)
├── requirements.txt
├── submission_metadata.yaml
├── .gitattributes                     # Git LFS config for *.npy, *.npz
├── ranker/
│   ├── config.py                      # All weights/thresholds — tune here
│   ├── jd_config.py                   # Parsed JD requirements (hardcoded)
│   ├── feature_scorer.py              # 5 scoring components
│   └── honeypot.py                    # 6-signal honeypot detector
├── precompute/
│   ├── 01_embed_candidates.py         # CLI script (local GPU)
│   ├── 01_embed_candidates_colab.ipynb # Colab T4 notebook
│   ├── 02_extract_features.py
│   ├── 03_generate_reasoning.py
│   └── test_scorer.py                 # Unit tests for all scoring components
└── artifacts/                         # Pre-computed, committed via Git LFS
    ├── embeddings.npy
    ├── candidate_ids.json
    ├── candidate_features.npz
    └── reasoning_cache.json
```
