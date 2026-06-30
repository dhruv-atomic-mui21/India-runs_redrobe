"""
honeypot.py — Detect synthetically-impossible "honeypot" candidate profiles.

The dataset contains ~80 honeypots with subtle internal contradictions.
Submissions with >10% honeypots in top-100 are disqualified at Stage 3.

Detection is multi-signal. We use a graduated penalty rather than a binary
flag to avoid false positives (legitimate unusual profiles get partial credit).
"""

import math
from typing import Any

from ranker.config import (
    HONEYPOT_EXPERT_ZERO_DURATION_THRESHOLD,
    HONEYPOT_MAX_EXPERT_SKILLS,
    HONEYPOT_DURATION_SLACK_MONTHS,
)


def compute_honeypot_penalty(candidate: dict[str, Any]) -> float:
    """
    Return a penalty multiplier in [0.0, 1.0]:
      - 0.0 → definite honeypot (hard disqualify)
      - 0.3 → likely honeypot (soft penalty)
      - 1.0 → no honeypot signals detected

    A multiplier is applied to the final composite score so borderline
    cases are ranked low rather than completely excluded, reducing the
    risk of false positives hurting recall.
    """
    skills   = candidate.get("skills", [])
    career   = candidate.get("career_history", [])
    profile  = candidate.get("profile", {})
    yoe      = float(profile.get("years_of_experience", 0))

    hard_honeypot_signals = 0
    soft_honeypot_signals = 0

    # -------------------------------------------------------------------------
    # Signal 1 (HARD): Expert proficiency with 0 months duration.
    # This is literally impossible — you cannot be an expert in something
    # you have used for zero months.
    # -------------------------------------------------------------------------
    expert_zero_duration = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 0) == 0
    )
    if expert_zero_duration >= HONEYPOT_EXPERT_ZERO_DURATION_THRESHOLD:
        hard_honeypot_signals += 1

    # -------------------------------------------------------------------------
    # Signal 2 (HARD): Implausibly high number of expert-level skills.
    # Real engineers typically have 1-3 deep expert skills. >8 is a red flag.
    # -------------------------------------------------------------------------
    expert_count = sum(1 for s in skills if s.get("proficiency") == "expert")
    if expert_count > HONEYPOT_MAX_EXPERT_SKILLS:
        hard_honeypot_signals += 1

    # -------------------------------------------------------------------------
    # Signal 3 (HARD): A single role's duration_months exceeds the candidate's
    # entire stated years_of_experience (with a small slack window).
    # e.g., "8 years at a company" but candidate has only 5 years total.
    # -------------------------------------------------------------------------
    max_yoe_months = yoe * 12 + HONEYPOT_DURATION_SLACK_MONTHS
    for role in career:
        role_duration = role.get("duration_months", 0)
        if role_duration > max_yoe_months and max_yoe_months > 0:
            hard_honeypot_signals += 1
            break  # One instance is enough

    # -------------------------------------------------------------------------
    # Signal 4 (SOFT): Skills with expert/advanced proficiency but extremely
    # short duration (< 3 months). Suspicious but not definitively impossible.
    # -------------------------------------------------------------------------
    suspicious_short = sum(
        1 for s in skills
        if s.get("proficiency") in ("expert", "advanced")
        and 0 < s.get("duration_months", 0) < 3
    )
    if suspicious_short >= 3:
        soft_honeypot_signals += 1

    # -------------------------------------------------------------------------
    # Signal 5 (SOFT): Total skill duration summed across all skills is more
    # than 3× the candidate's stated experience (parallelism is expected, but
    # there's a plausibility ceiling).
    # -------------------------------------------------------------------------
    total_skill_months = sum(s.get("duration_months", 0) for s in skills)
    if yoe > 0 and total_skill_months > yoe * 12 * 3:
        soft_honeypot_signals += 1

    # -------------------------------------------------------------------------
    # Signal 6 (SOFT): Years of experience claimed is < 1 year but career
    # history shows multiple roles, each with >6 months duration.
    # -------------------------------------------------------------------------
    if yoe < 1.0 and len(career) > 1:
        long_roles = sum(1 for r in career if r.get("duration_months", 0) > 6)
        if long_roles >= 2:
            soft_honeypot_signals += 1

    # -------------------------------------------------------------------------
    # Aggregate into penalty multiplier
    # -------------------------------------------------------------------------
    if hard_honeypot_signals >= 2:
        return 0.0   # Definite honeypot — zero out
    if hard_honeypot_signals == 1:
        return 0.15  # Very likely honeypot — near-zero
    if soft_honeypot_signals >= 2:
        return 0.30  # Suspicious — heavy penalty
    if soft_honeypot_signals == 1:
        return 0.70  # Mildly suspicious — light penalty

    return 1.0  # Clean profile


def is_definite_honeypot(candidate: dict[str, Any]) -> bool:
    """Convenience: returns True if penalty == 0.0 (hard disqualify)."""
    return compute_honeypot_penalty(candidate) == 0.0
