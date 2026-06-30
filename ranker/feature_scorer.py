"""
feature_scorer.py — All five scoring components for the multi-signal ranker.

Each function takes a single candidate dict and returns a float in [0.0, 1.0].
The composite score is computed in rank.py using weights from config.py.

Component overview:
  1. structured_fit_score  — title, experience, company type, location
  2. skill_quality_score   — weighted skill match (proficiency × duration × endorsements)
  3. availability_score    — behavioral signals (open_to_work, recency, response rate)
  4. credibility_score     — github, verified signals, assessment scores, education
  5. salary_fit_multiplier — soft penalty if salary expectations >> startup band

Note: semantic_score (cosine similarity) is computed by rank.py using the
pre-built FAISS index and is NOT in this file.
"""

import math
from datetime import date, datetime
from typing import Any

from ranker.config import (
    # Title scoring
    POSITIVE_TITLES, NEUTRAL_TITLES, ANTI_TITLE_KEYWORDS, TITLE_SCORE,
    # Experience
    EXP_LOW, EXP_HIGH, EXP_IDEAL,
    # Consulting
    CONSULTING_FIRMS, CONSULTING_ONLY_PENALTY,
    # Location
    PREFERRED_CITIES, TIER1_CITIES, LOCATION_SCORE, RELOCATION_BONUS,
    # Skills
    REQUIRED_SKILLS, NICE_TO_HAVE_SKILLS,
    PROFICIENCY_WEIGHTS, SKILL_DURATION_CAP_MONTHS,
    SKILL_ENDORSEMENT_FACTOR, NICE_TO_HAVE_WEIGHT,
    # Availability
    RECENCY_HALF_LIFE_DAYS, NOTICE_PREFERRED_DAYS, NOTICE_MAX_DAYS,
    AVAILABILITY_WEIGHTS,
    # Credibility
    CREDIBILITY_WEIGHTS, EDUCATION_TIER_SCORES,
    # Salary
    SALARY_FIT_ENABLED, SALARY_STARTUP_BAND_MAX, SALARY_HARD_MAX,
    SALARY_PENALTY_SOFT, SALARY_PENALTY_HARD,
)

TODAY = date.today()


# =============================================================================
# Utility helpers
# =============================================================================

def _sigmoid_fit(value: float, low: float, high: float, ideal: float) -> float:
    """
    Smooth score that peaks at `ideal` and falls off symmetrically toward
    `low` and `high`. Returns [0, 1].
    """
    if low <= value <= high:
        # Gaussian-like peak centered on ideal, width = (high-low)/2
        half_width = (high - low) / 2
        return math.exp(-((value - ideal) ** 2) / (2 * half_width ** 2))
    elif value < low:
        # Sigmoid decay below low
        return 1.0 / (1.0 + math.exp(-(value - low + 1)))
    else:
        # Sigmoid decay above high
        return 1.0 / (1.0 + math.exp(value - high - 1))


def _parse_date(date_str: str | None) -> date | None:
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def _normalize(value: float, max_val: float = 1.0) -> float:
    return max(0.0, min(1.0, value / max_val if max_val > 0 else 0.0))


# =============================================================================
# 1. Structured Fit Score
# Kills keyword stuffers (wrong title) and consulting-only profiles.
# This is the HIGHEST leverage component for NDCG@10.
# =============================================================================

def structured_fit_score(candidate: dict[str, Any]) -> float:
    """
    Returns [0.0, 1.0] based on:
      - Current title classification (0.35 weight)
      - Years of experience fit (0.25 weight)
      - Company type (consulting penalty) (0.20 weight)
      - Location fit (0.15 weight)
      - Industry/domain fit (0.05 weight)
    """
    profile = candidate.get("profile", {})
    career  = candidate.get("career_history", [])

    # --- Title scoring (most important sub-signal) ---
    raw_title = (profile.get("current_title") or "").lower().strip()
    title_score = _classify_title(raw_title)

    # --- Experience scoring ---
    yoe = float(profile.get("years_of_experience", 0))
    exp_score = _sigmoid_fit(yoe, EXP_LOW, EXP_HIGH, EXP_IDEAL)

    # --- Company type / consulting penalty ---
    company_score = _company_type_score(career)

    # --- Location scoring ---
    location_raw = (profile.get("location") or "").lower()
    country_raw  = (profile.get("country") or "").lower()
    willing      = bool(candidate.get("redrob_signals", {}).get("willing_to_relocate", False))
    loc_score    = _location_score(location_raw, country_raw, willing)

    # --- Domain / industry fit (secondary signal) ---
    industry_score = _industry_fit(career, profile)

    composite = (
        0.35 * title_score
      + 0.25 * exp_score
      + 0.20 * company_score
      + 0.15 * loc_score
      + 0.05 * industry_score
    )
    return max(0.0, min(1.0, composite))


def _classify_title(title: str) -> float:
    """Return 1.0, 0.4, or 0.0 based on title classification."""
    if not title:
        return TITLE_SCORE["neutral"]

    # Check for anti-title keywords (exact word boundary matching)
    title_words = set(title.replace("/", " ").replace("-", " ").split())
    for kw in ANTI_TITLE_KEYWORDS:
        kw_words = set(kw.split())
        if kw_words.issubset(title_words):
            return TITLE_SCORE["anti"]

    # Check positive titles (exact match on full title)
    if title in POSITIVE_TITLES:
        return TITLE_SCORE["positive"]

    # Check neutral titles
    if title in NEUTRAL_TITLES:
        return TITLE_SCORE["neutral"]

    # Partial positive match: contains AI/ML/NLP/search keywords
    positive_keywords = {
        "ai", "ml", "machine learning", "deep learning",
        "nlp", "data scientist", "search", "ranking", "retrieval",
        "research", "applied", "founding",
    }
    for kw in positive_keywords:
        if kw in title:
            return TITLE_SCORE["positive"] * 0.85  # Slight discount for unlisted titles

    return TITLE_SCORE["neutral"]


def _company_type_score(career: list[dict]) -> float:
    """
    Returns 1.0 normally, CONSULTING_ONLY_PENALTY if ALL companies
    in career history are consulting firms.
    The JD explicitly says: OK if prior product-company experience exists.
    """
    if not career:
        return 0.5  # No history is uncertain

    non_consulting = 0
    for role in career:
        company = (role.get("company") or "").lower()
        is_consulting = any(firm in company for firm in CONSULTING_FIRMS)
        if not is_consulting:
            non_consulting += 1

    if non_consulting == 0:
        return CONSULTING_ONLY_PENALTY
    return 1.0


def _location_score(location: str, country: str, willing_to_relocate: bool) -> float:
    """Score based on proximity to Pune/Noida, with relocation bonus."""
    # Check preferred cities
    for city in PREFERRED_CITIES:
        if city in location:
            return LOCATION_SCORE["preferred"]

    # Check Tier-1 Indian cities
    for city in TIER1_CITIES:
        if city in location:
            score = LOCATION_SCORE["tier1"]
            if willing_to_relocate:
                score += RELOCATION_BONUS
            return min(1.0, score)

    # Check if in India
    if "india" in country or "in" == country:
        score = LOCATION_SCORE["india"]
        if willing_to_relocate:
            score += RELOCATION_BONUS
        return min(1.0, score)

    # Overseas
    score = LOCATION_SCORE["overseas"]
    if willing_to_relocate:
        score += RELOCATION_BONUS
    return min(1.0, score)


def _industry_fit(career: list[dict], profile: dict) -> float:
    """
    Prefer candidates with AI/ML/Tech product company experience.
    Slight bonus for startups (JD is a startup).
    """
    GOOD_INDUSTRIES = {
        "artificial intelligence", "machine learning", "nlp",
        "software", "saas", "technology", "fintech", "edtech",
        "health tech", "e-commerce", "internet", "product",
        "data", "cloud", "enterprise software",
    }
    BAD_INDUSTRIES = {
        "manufacturing", "civil construction", "automotive",
        "textiles", "agriculture", "retail (non-tech)",
    }

    current_industry = (profile.get("current_industry") or "").lower()
    # Check current industry
    for good in GOOD_INDUSTRIES:
        if good in current_industry:
            return 1.0

    # Check career history industries
    tech_roles = 0
    for role in career:
        industry = (role.get("industry") or "").lower()
        for good in GOOD_INDUSTRIES:
            if good in industry:
                tech_roles += 1
                break

    if tech_roles > 0:
        return min(1.0, 0.5 + (tech_roles / max(len(career), 1)) * 0.5)

    # Check for startup size signal (company_size 1-10 or 11-50)
    current_size = profile.get("current_company_size", "")
    if current_size in ("1-10", "11-50", "51-200"):
        return 0.7  # Startup experience is culturally relevant

    return 0.4


# =============================================================================
# 2. Skill Quality Score
# NOT raw keyword count — weighted by proficiency × duration × endorsements.
# =============================================================================

def skill_quality_score(candidate: dict[str, Any]) -> float:
    """
    Returns [0.0, 1.0].

    For each skill in the candidate's profile:
      - Score required skills at full weight
      - Score nice-to-have skills at NICE_TO_HAVE_WEIGHT of required weight
      - Each skill score = proficiency_weight × duration_cap × endorsement_boost
      - Bonus from platform skill_assessment_scores (verified scores)
    """
    skills   = candidate.get("skills", [])
    signals  = candidate.get("redrob_signals", {})
    assessment_scores = signals.get("skill_assessment_scores", {})

    if not skills:
        return 0.0

    raw_score = 0.0
    max_possible = 0.0

    # Per-skill scoring
    for skill in skills:
        name        = (skill.get("name") or "").lower().strip()
        proficiency = (skill.get("proficiency") or "beginner").lower()
        duration    = float(skill.get("duration_months", 0))
        endorsements = float(skill.get("endorsements", 0))

        prof_weight   = PROFICIENCY_WEIGHTS.get(proficiency, 0.2)
        duration_cap  = min(duration / SKILL_DURATION_CAP_MONTHS, 1.0)
        endorse_boost = 1.0 + math.sqrt(endorsements) * SKILL_ENDORSEMENT_FACTOR

        # Match against required skills
        is_required    = _match_skill_name(name, REQUIRED_SKILLS)
        is_nice        = not is_required and _match_skill_name(name, NICE_TO_HAVE_SKILLS)

        if is_required:
            weight = 1.0
            max_possible += weight  # Maximum possible per required skill
        elif is_nice:
            weight = NICE_TO_HAVE_WEIGHT
            max_possible += weight
        else:
            continue  # Irrelevant skill — skip

        # Base skill score
        skill_score = prof_weight * duration_cap * endorse_boost * weight

        # Platform assessment bonus (verified, independent of self-report)
        for assess_name, assess_val in assessment_scores.items():
            if _match_skill_name(assess_name.lower(), {name}):
                # Normalize 0-100 → 0-0.2 bonus on top of skill score
                skill_score += (assess_val / 100.0) * 0.2 * weight
                break

        raw_score += skill_score

    if max_possible == 0.0:
        return 0.0

    # Normalize. Cap at 1.0.
    return min(1.0, raw_score / (max_possible * 1.5))  # 1.5 denominator: realistic ceiling


def _match_skill_name(name: str, skill_set: set) -> bool:
    """Fuzzy match: exact or substring match against skill set."""
    if name in skill_set:
        return True
    for s in skill_set:
        if s in name or name in s:
            return True
    return False


# =============================================================================
# 3. Availability Score
# The JD explicitly calls out: "active on Redrob platform" and
# "behavioral signals are often more predictive than static profile."
# =============================================================================

def availability_score(candidate: dict[str, Any]) -> float:
    """
    Returns [0.0, 1.0] based on behavioral signals from redrob_signals.

    Components (from AVAILABILITY_WEIGHTS):
      open_to_work:            30%  — explicit flag
      recruiter_response_rate: 25%  — actually responds to recruiters
      recency:                 20%  — recently active on platform
      notice_period:           15%  — prefer < 30 days notice
      interview_completion:    10%  — actually shows up to interviews
    """
    signals = candidate.get("redrob_signals", {})
    if not signals:
        return 0.3  # No signals: assume somewhat available

    # Open to work
    open_flag = 1.0 if signals.get("open_to_work_flag", False) else 0.0

    # Recruiter response rate (already 0-1)
    response_rate = float(signals.get("recruiter_response_rate", 0.0))

    # Recency: exponential decay from last_active_date
    last_active = _parse_date(signals.get("last_active_date"))
    if last_active:
        days_inactive = (TODAY - last_active).days
        recency = math.exp(-days_inactive / RECENCY_HALF_LIFE_DAYS)
    else:
        recency = 0.0

    # Notice period: prefer <30 days, penalize >90 days
    notice_days = float(signals.get("notice_period_days", 60))
    if notice_days <= NOTICE_PREFERRED_DAYS:
        notice_score = 1.0
    elif notice_days <= NOTICE_MAX_DAYS:
        # Linear decay from preferred to max
        notice_score = 1.0 - (notice_days - NOTICE_PREFERRED_DAYS) / (NOTICE_MAX_DAYS - NOTICE_PREFERRED_DAYS) * 0.7
    else:
        notice_score = 0.1  # >90 days is a significant barrier

    # Interview completion rate (already 0-1)
    interview_rate = float(signals.get("interview_completion_rate", 0.5))

    composite = (
        AVAILABILITY_WEIGHTS["open_to_work"]            * open_flag
      + AVAILABILITY_WEIGHTS["recruiter_response_rate"] * response_rate
      + AVAILABILITY_WEIGHTS["recency"]                 * recency
      + AVAILABILITY_WEIGHTS["notice_period"]           * notice_score
      + AVAILABILITY_WEIGHTS["interview_completion"]    * interview_rate
    )
    return max(0.0, min(1.0, composite))


# =============================================================================
# 4. Credibility Score
# GitHub activity, verified signals, platform assessment scores, education tier.
# =============================================================================

def credibility_score(candidate: dict[str, Any]) -> float:
    """
    Returns [0.0, 1.0].

    Components (from CREDIBILITY_WEIGHTS):
      github:         35%  — GitHub activity score (0-100, -1 if no GitHub)
      verification:   20%  — email + phone + linkedin (avg of 3 booleans)
      completeness:   20%  — profile_completeness_score / 100
      assessment:     15%  — avg relevant skill_assessment_scores
      education_tier: 10%  — best education tier among degrees
    """
    signals   = candidate.get("redrob_signals", {})
    education = candidate.get("education", [])

    # GitHub activity (0-100 → 0-1; -1 means no GitHub linked)
    github_raw = float(signals.get("github_activity_score", -1))
    if github_raw < 0:
        github_score = 0.0  # No GitHub is a mild negative signal for this role
    else:
        github_score = github_raw / 100.0

    # Verification (each bool = 0/1, average of 3)
    verified = (
        float(signals.get("verified_email", False))
      + float(signals.get("verified_phone", False))
      + float(signals.get("linkedin_connected", False))
    ) / 3.0

    # Profile completeness
    completeness = float(signals.get("profile_completeness_score", 50)) / 100.0

    # Platform assessment scores (for relevant skills only)
    assessment_dict = signals.get("skill_assessment_scores", {})
    relevant_assess = []
    for skill_name, score_val in assessment_dict.items():
        if _match_skill_name(skill_name.lower(), REQUIRED_SKILLS):
            relevant_assess.append(score_val)
    if relevant_assess:
        assessment_score = sum(relevant_assess) / (len(relevant_assess) * 100.0)
    else:
        assessment_score = 0.3  # No platform assessments: neutral

    # Education tier bonus
    edu_score = _education_tier_score(education)

    composite = (
        CREDIBILITY_WEIGHTS["github"]          * github_score
      + CREDIBILITY_WEIGHTS["verification"]    * verified
      + CREDIBILITY_WEIGHTS["completeness"]    * completeness
      + CREDIBILITY_WEIGHTS["assessment"]      * assessment_score
      + CREDIBILITY_WEIGHTS["education_tier"]  * edu_score
    )
    return max(0.0, min(1.0, composite))


def _education_tier_score(education: list[dict]) -> float:
    """Return the best (highest) tier score across all degrees."""
    if not education:
        return EDUCATION_TIER_SCORES["unknown"]

    tier_values = []
    for edu in education:
        tier = (edu.get("tier") or "unknown").lower()
        tier_values.append(EDUCATION_TIER_SCORES.get(tier, EDUCATION_TIER_SCORES["unknown"]))

    return max(tier_values)


# =============================================================================
# 5. Salary Fit Multiplier
# Not a scoring component — applied as a multiplier post-composite.
# Penalizes candidates whose minimum salary far exceeds startup band.
# =============================================================================

def salary_fit_multiplier(candidate: dict[str, Any]) -> float:
    """
    Returns a multiplier in (0.0, 1.0]:
      - 1.0 if salary_fit is disabled or salary is within band
      - SALARY_PENALTY_SOFT if min > SALARY_STARTUP_BAND_MAX
      - SALARY_PENALTY_HARD if min > SALARY_HARD_MAX
    """
    if not SALARY_FIT_ENABLED:
        return 1.0

    signals = candidate.get("redrob_signals", {})
    salary  = signals.get("expected_salary_range_inr_lpa", {})
    if not salary:
        return 1.0

    min_salary = float(salary.get("min", 0))

    if min_salary > SALARY_HARD_MAX:
        return SALARY_PENALTY_HARD
    if min_salary > SALARY_STARTUP_BAND_MAX:
        return SALARY_PENALTY_SOFT
    return 1.0


# =============================================================================
# Composite feature extraction (for pre-computation phase)
# Returns all components as a dict — useful for numpy array construction.
# =============================================================================

def extract_all_features(candidate: dict[str, Any]) -> dict[str, float]:
    """Extract all feature scores for a candidate into a flat dict."""
    return {
        "structured_fit": structured_fit_score(candidate),
        "skill_quality":  skill_quality_score(candidate),
        "availability":   availability_score(candidate),
        "credibility":    credibility_score(candidate),
        "salary_mult":    salary_fit_multiplier(candidate),
    }


# Column order — matches 02_extract_features.py and rank.py expectations
FEATURE_COLS = [
    "structured_fit",
    "skill_quality",
    "availability",
    "credibility",
    "salary_mult",
    "honeypot_penalty",
]
