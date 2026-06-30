#!/usr/bin/env python3
"""
03_generate_reasoning.py — Pre-computation Step 3.

Generates LLM-quality reasoning strings for the top-N pre-ranked candidates
using OpenRouter API. Results are cached as a JSON file so the ranking step
can do a dict lookup with ZERO network calls (satisfying the no-network constraint).

Prerequisites: Run AFTER 01 and 02, and after a preliminary rank.py run
to identify the estimated top-500 candidates.

Saves:
  artifacts/reasoning_cache.json — {CAND_ID: "reasoning string"}

Usage:
  python precompute/03_generate_reasoning.py \\
      --candidates    ./candidates.jsonl \\
      --preliminary   ./artifacts/preliminary_ranking.json \\
      --out           ./artifacts/reasoning_cache.json \\
      --top-n         500 \\
      --model         openai/gpt-4o-mini \\
      [--api-key      YOUR_OPENROUTER_KEY]  # or set OPENROUTER_API_KEY env var

Recommended free/cheap OpenRouter models (ordered by quality):
  - openai/gpt-4o-mini          (fast, cheap, good quality)
  - meta-llama/llama-3.1-8b-instruct (free tier)
  - google/gemma-3-12b-it:free  (free tier)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from ranker.config import REASONING_CACHE_TOP_N, REASONING_FALLBACK_TEMPLATE

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """You are a senior technical recruiter writing concise, specific ranking justifications for a recruiter dashboard. 

Rules:
- Write exactly 1-2 sentences.
- Reference specific facts from the profile (title, years of experience, company, named skills, behavioral signals).
- Connect explicitly to the JD requirements: production embeddings/retrieval, vector databases, Python, evaluation frameworks, startup culture.
- Acknowledge gaps honestly (wrong domain, high notice period, inactive, etc.).
- Do NOT hallucinate. Every claim must exist in the profile data provided.
- Vary your language — do NOT use the same sentence structure for every candidate.
- Tone should match the rank: top candidates get positive framing; bottom candidates get honest concern framing."""

JD_SUMMARY = """JD: Senior AI Engineer, Founding Team at Redrob AI (Pune/Noida).
Requires: production embeddings/retrieval (BGE, sentence-transformers, FAISS, Pinecone, Weaviate, Qdrant), 
vector databases, strong Python, ranking evaluation (NDCG, MRR, MAP). 
Ideal: 6-8 yrs, applied ML at product companies (not pure consulting or research).
Startup culture: tilt toward shipper over researcher, 3+ yr commitment expected.
Disqualifiers: consulting-only career, no production deployment, wrong domain (CV/speech/robotics only)."""


def build_reasoning_prompt(candidate: dict, rank: int, score: float) -> str:
    p = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])
    edu    = candidate.get("education", [])

    title  = p.get("current_title", "Unknown")
    company = p.get("current_company", "Unknown")
    yoe    = p.get("years_of_experience", 0)
    location = p.get("location", "Unknown")
    country  = p.get("country", "Unknown")

    top_skills = sorted(
        [s for s in skills if s.get("proficiency") in ("expert", "advanced")],
        key=lambda x: x.get("duration_months", 0), reverse=True
    )[:6]
    skill_str = ", ".join(
        f"{s['name']} ({s['proficiency']}, {s.get('duration_months', 0)}mo)"
        for s in top_skills
    )

    career_str = "; ".join(
        f"{r.get('title')} at {r.get('company')} ({r.get('duration_months', 0)}mo)"
        for r in career[:3]
    )

    open_to_work   = signals.get("open_to_work_flag", False)
    last_active    = signals.get("last_active_date", "unknown")
    response_rate  = signals.get("recruiter_response_rate", 0)
    notice_days    = signals.get("notice_period_days", 60)
    github_score   = signals.get("github_activity_score", -1)

    edu_str = "; ".join(
        f"{e.get('degree')} in {e.get('field_of_study')} from {e.get('institution')} ({e.get('tier', 'unknown')})"
        for e in edu[:2]
    )

    return f"""Rank #{rank} | Score: {score:.4f}
{JD_SUMMARY}

CANDIDATE PROFILE:
- Title: {title} | Company: {company} | YoE: {yoe} | Location: {location}, {country}
- Top skills: {skill_str or 'none listed'}
- Career: {career_str}
- Education: {edu_str or 'not specified'}
- Open to work: {open_to_work} | Last active: {last_active}
- Recruiter response rate: {response_rate:.0%} | Notice period: {notice_days} days
- GitHub activity score: {github_score if github_score >= 0 else 'no GitHub linked'}

Write a 1-2 sentence ranking justification for this candidate:"""


def call_openrouter(prompt: str, model: str, api_key: str, retries: int = 3) -> str | None:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/redrob-ranker",
        "X-Title": "Redrob Hackathon Ranker",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        "max_tokens": 150,
        "temperature": 0.3,
    }
    for attempt in range(retries):
        try:
            resp = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except requests.exceptions.HTTPError as e:
            if resp.status_code == 429:  # Rate limit
                wait = 2 ** attempt * 5
                print(f"\n[reasoning] Rate limited. Waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"\n[reasoning] HTTP error {resp.status_code}: {e}")
                return None
        except Exception as e:
            print(f"\n[reasoning] Error: {e}")
            if attempt < retries - 1:
                time.sleep(2)
    return None


def fallback_reasoning(candidate: dict, score: float) -> str:
    p = candidate.get("profile", {})
    title   = p.get("current_title", "Unknown")
    yoe     = p.get("years_of_experience", 0)
    company = p.get("current_company", "Unknown")
    skills  = candidate.get("skills", [])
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
        title=title, yoe=yoe, company=company, n_req=n_req, score=score
    )


def main():
    parser = argparse.ArgumentParser(description="Generate LLM reasoning for top-N candidates")
    parser.add_argument("--candidates",  default="./candidates.jsonl")
    parser.add_argument("--preliminary", default="./artifacts/preliminary_ranking.json",
                        help="JSON list of {candidate_id, rank, score} from preliminary rank.py run")
    parser.add_argument("--out",         default="./artifacts/reasoning_cache.json")
    parser.add_argument("--top-n",       type=int, default=REASONING_CACHE_TOP_N,
                        help=f"Generate reasoning for top-N candidates (default: {REASONING_CACHE_TOP_N})")
    parser.add_argument("--model",       default="openai/gpt-4o-mini",
                        help="OpenRouter model ID")
    parser.add_argument("--api-key",     default=None,
                        help="OpenRouter API key (or set OPENROUTER_API_KEY env var)")
    parser.add_argument("--delay",       type=float, default=0.5,
                        help="Seconds between API calls (default: 0.5)")
    parser.add_argument("--resume",      action="store_true",
                        help="Skip candidates already in output file")
    args = parser.parse_args()

    # API key
    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("[reasoning] ERROR: No API key. Set OPENROUTER_API_KEY or use --api-key.")
        sys.exit(1)

    # Load preliminary ranking
    prelim_path = Path(args.preliminary)
    if not prelim_path.exists():
        print(f"[reasoning] ERROR: {prelim_path} not found.")
        print("[reasoning] Run rank.py first to generate a preliminary ranking:")
        print("[reasoning]   python rank.py --candidates ./candidates.jsonl --out ./artifacts/preliminary_ranking.json --top-n 600")
        sys.exit(1)

    prelim = json.loads(prelim_path.read_text(encoding="utf-8"))
    # Sort by rank ascending, take top-N
    prelim.sort(key=lambda x: x["rank"])
    top_n = prelim[:args.top_n]
    top_ids_ranked = [(row["candidate_id"], row.get("rank", i+1), row.get("score", 0.0))
                      for i, row in enumerate(top_n)]
    top_ids_set = {cid for cid, _, _ in top_ids_ranked}

    print(f"[reasoning] Will generate reasoning for {len(top_ids_ranked)} candidates")
    print(f"[reasoning] Model: {args.model}")

    # Load existing cache (for resume)
    out_path = Path(args.out)
    cache: dict[str, str] = {}
    if args.resume and out_path.exists():
        cache = json.loads(out_path.read_text(encoding="utf-8"))
        already_done = sum(1 for cid, _, _ in top_ids_ranked if cid in cache)
        print(f"[reasoning] Resuming: {already_done} already cached, {len(top_ids_ranked) - already_done} remaining")

    # Load candidate profiles for top-N (stream the big file)
    print("[reasoning] Loading candidate profiles...")
    candidate_profiles: dict[str, dict] = {}
    with open(args.candidates, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            cid = c.get("candidate_id", "")
            if cid in top_ids_set:
                candidate_profiles[cid] = c
                if len(candidate_profiles) == len(top_ids_set):
                    break  # Found all we need

    print(f"[reasoning] Loaded {len(candidate_profiles)} candidate profiles")

    # Generate reasoning
    success_count = 0
    fallback_count = 0

    with tqdm(top_ids_ranked, desc="Generating reasoning") as pbar:
        for cid, rank, score in pbar:
            pbar.set_postfix({"ok": success_count, "fallback": fallback_count})

            # Skip if already cached
            if cid in cache:
                success_count += 1
                continue

            candidate = candidate_profiles.get(cid)
            if not candidate:
                cache[cid] = fallback_reasoning({"profile": {"current_title": "Unknown",
                    "years_of_experience": 0, "current_company": "Unknown"}, "skills": []}, score)
                fallback_count += 1
                continue

            prompt  = build_reasoning_prompt(candidate, rank, score)
            result  = call_openrouter(prompt, args.model, api_key)

            if result:
                cache[cid] = result
                success_count += 1
            else:
                cache[cid] = fallback_reasoning(candidate, score)
                fallback_count += 1

            # Save incrementally every 25 candidates
            if (success_count + fallback_count) % 25 == 0:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

            time.sleep(args.delay)

    # Final save
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[reasoning] Done!")
    print(f"[reasoning] LLM generated:  {success_count}")
    print(f"[reasoning] Fallback used:  {fallback_count}")
    print(f"[reasoning] Cache size:     {len(cache)}")
    print(f"[reasoning] Saved → {out_path}")


if __name__ == "__main__":
    main()
