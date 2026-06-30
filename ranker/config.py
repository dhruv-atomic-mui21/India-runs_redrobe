"""
config.py — Central configuration for all scoring weights and constants.
Edit this file to tune the ranker without touching scoring logic.
"""

# =============================================================================
# Multi-signal scoring weights (must sum to 1.0)
# =============================================================================
WEIGHTS = {
    "semantic":       0.30,   # Cosine similarity from FAISS (semantic fit)
    "structured_fit": 0.25,   # Title / experience / company type / location
    "skill_quality":  0.20,   # Weighted skill match (proficiency × duration × endorsements)
    "availability":   0.15,   # Behavioral signals (open_to_work, recency, response rate)
    "credibility":    0.10,   # GitHub, verified signals, assessment scores, education
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"


# =============================================================================
# Structured fit: title classification
# =============================================================================
POSITIVE_TITLES = {
    "ai engineer", "senior ai engineer", "staff ai engineer",
    "ml engineer", "senior ml engineer", "staff ml engineer",
    "machine learning engineer", "senior machine learning engineer",
    "nlp engineer", "senior nlp engineer",
    "research engineer", "applied scientist", "applied ml engineer",
    "data scientist", "senior data scientist", "lead data scientist",
    "software engineer", "backend engineer", "senior software engineer",
    "senior backend engineer", "platform engineer", "infrastructure engineer",
    "search engineer", "ranking engineer", "retrieval engineer",
    "founding engineer", "principal engineer",
}

NEUTRAL_TITLES = {
    "data engineer", "analytics engineer", "bi engineer",
    "product manager", "technical lead", "engineering manager",
    "devops engineer", "site reliability engineer", "full stack engineer",
    "junior ml engineer", "junior ai engineer", "junior data scientist",
}

# Any title containing these substrings → score 0.0
ANTI_TITLE_KEYWORDS = {
    "marketing", "hr", "human resource", "sales", "accountant",
    "graphic designer", "content writer", "civil engineer",
    "mechanical engineer", "customer support", "customer service",
    "supply chain", "finance", "legal", "recruiter", "talent",
    "operations manager",  # non-tech ops
}

TITLE_SCORE = {
    "positive": 1.0,
    "neutral":  0.4,
    "anti":     0.0,
}


# =============================================================================
# Structured fit: experience range
# JD says 5-9 years; ideal center ~7; flexible for strong other signals
# =============================================================================
EXP_LOW   = 4.0   # Soft lower bound (below → penalty)
EXP_HIGH  = 10.0  # Soft upper bound (above → penalty)
EXP_IDEAL = 7.0   # Centre of sigmoid


# =============================================================================
# Structured fit: consulting-only penalty
# JD explicitly disqualifies all-consulting career histories
# =============================================================================
CONSULTING_FIRMS = {
    "tcs", "tata consultancy", "infosys", "wipro", "accenture",
    "cognizant", "capgemini", "hcl", "tech mahindra", "mphasis",
    "hexaware", "niit technologies", "l&t infotech", "ltimindtree",
    "persistent systems", "zensar", "mastech", "syntel",
}
CONSULTING_ONLY_PENALTY = 0.50   # Applied if ALL companies in history are consulting


# =============================================================================
# Structured fit: location scoring
# JD: Pune/Noida preferred; Tier-1 Indian cities welcome; outside India: case-by-case
# =============================================================================
PREFERRED_CITIES = {"pune", "noida"}
TIER1_CITIES = {
    "hyderabad", "mumbai", "delhi", "bangalore", "bengaluru",
    "chennai", "gurgaon", "gurugram", "kolkata", "ahmedabad",
}
LOCATION_SCORE = {
    "preferred": 1.0,  # Pune/Noida
    "tier1":     0.9,  # Other Tier-1 Indian cities
    "india":     0.75, # India, city not recognized
    "overseas":  0.55, # Outside India (not disqualifying, just lower)
}
RELOCATION_BONUS = 0.05  # Added if willing_to_relocate = True


# =============================================================================
# Skill quality: required and nice-to-have skills from JD
# =============================================================================
REQUIRED_SKILLS = {
    # Core retrieval/ranking (JD says "absolutely need")
    "embeddings", "sentence-transformers", "sentence transformers",
    "bge", "e5", "openai embeddings",
    "retrieval", "information retrieval", "semantic search",
    "vector database", "vector search", "vector db",
    "faiss", "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "elasticsearch", "hybrid search",
    "ranking", "reranking", "re-ranking", "learning to rank",
    "ndcg", "mrr", "map", "evaluation framework",
    # Programming (JD: "Strong Python. Yes really.")
    "python",
    # NLP / ML (core for the role)
    "nlp", "natural language processing",
    "transformers", "bert", "roberta",
    "pytorch", "tensorflow", "jax",
    "machine learning", "deep learning",
    "llm", "large language model", "llms",
    "rag", "retrieval augmented generation",
}

NICE_TO_HAVE_SKILLS = {
    # JD "things we'd like you to have"
    "fine-tuning", "fine tuning", "lora", "qlora", "peft",
    "xgboost", "lightgbm", "learning to rank",
    "distributed systems", "kafka", "spark",
    "a/b testing", "ab testing", "online evaluation",
    "open source", "github",
    # Bonus: tools adjacent to the stack
    "docker", "kubernetes", "fastapi", "flask", "ray",
    "huggingface", "hugging face", "langchain",
}

PROFICIENCY_WEIGHTS = {
    "expert":       1.00,
    "advanced":     0.75,
    "intermediate": 0.50,
    "beginner":     0.20,
}

SKILL_DURATION_CAP_MONTHS = 36   # Cap skill duration at 3 years for scoring
SKILL_ENDORSEMENT_FACTOR  = 0.10 # sqrt(endorsements) * factor
NICE_TO_HAVE_WEIGHT       = 0.30 # Nice-to-have skills count at 30% of required


# =============================================================================
# Availability: behavioral signal scoring
# =============================================================================
RECENCY_HALF_LIFE_DAYS     = 60   # Exponential decay: e^(-days/half_life)
NOTICE_PREFERRED_DAYS      = 30   # JD: "sub-30-day notice is ideal; can buy out 30 days"
NOTICE_MAX_DAYS            = 90   # Above this → steep penalty

AVAILABILITY_WEIGHTS = {
    "open_to_work":             0.30,
    "recruiter_response_rate":  0.25,
    "recency":                  0.20,
    "notice_period":            0.15,
    "interview_completion":     0.10,
}


# =============================================================================
# Credibility: github, verification, platform signals
# =============================================================================
CREDIBILITY_WEIGHTS = {
    "github":              0.35,
    "verification":        0.20,  # email + phone + linkedin (avg of 3)
    "completeness":        0.20,
    "assessment":          0.15,  # avg skill_assessment_scores for relevant skills
    "education_tier":      0.10,
}

EDUCATION_TIER_SCORES = {
    "tier_1":   1.0,    # IIT, IISc, BITS, NIT Top tier
    "tier_2":   0.75,
    "tier_3":   0.50,
    "tier_4":   0.25,
    "unknown":  0.40,   # Unknown is ambiguous, give partial credit
}


# =============================================================================
# Salary fit
# JD: startup founding team; likely 25–60 LPA range
# Penalize candidates whose minimum expectation >> 60 LPA
# =============================================================================
SALARY_FIT_ENABLED       = True
SALARY_STARTUP_BAND_MAX  = 60.0  # LPA — above this, apply soft penalty
SALARY_HARD_MAX          = 100.0 # LPA — above this, apply hard penalty
SALARY_PENALTY_SOFT      = 0.90  # Multiply score by this if min > band_max
SALARY_PENALTY_HARD      = 0.75  # Multiply score by this if min > hard_max


# =============================================================================
# Honeypot detection thresholds
# =============================================================================
HONEYPOT_EXPERT_ZERO_DURATION_THRESHOLD = 2   # >= 2 expert skills with 0 duration → honeypot
HONEYPOT_MAX_EXPERT_SKILLS              = 8   # > 8 expert skills → honeypot
HONEYPOT_DURATION_SLACK_MONTHS          = 6   # Allow 6-month slack on experience checks


# =============================================================================
# FAISS retrieval settings
# =============================================================================
FAISS_TOP_K           = 1000   # Pre-filter with FAISS, then full-score top-1000
EMBEDDING_MODEL       = "BAAI/bge-base-en-v1.5"
EMBEDDING_DIM         = 768
EMBEDDING_BATCH_SIZE  = 256    # Batch size for GPU pre-computation
BGE_QUERY_PREFIX      = "Represent this sentence for searching relevant passages: "


# =============================================================================
# Output settings
# =============================================================================
TOP_N_OUTPUT          = 100    # Final submission: top 100
REASONING_CACHE_TOP_N = 500    # Pre-compute reasoning for top-500 (safety margin)
REASONING_FALLBACK_TEMPLATE = (
    "{title} with {yoe:.1f} yrs exp at {company}; "
    "{n_req} core skills explicitly matched. Semantic profile scored {score:.3f} overall."
)


# =============================================================================
# File paths (relative to repo root)
# =============================================================================
ARTIFACTS_DIR         = "artifacts"
EMBEDDINGS_FILE       = "artifacts/embeddings.npy"
CANDIDATE_IDS_FILE    = "artifacts/candidate_ids.json"
FEATURES_FILE         = "artifacts/candidate_features.npz"
REASONING_CACHE_FILE  = "artifacts/reasoning_cache.json"
