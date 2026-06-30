"""
jd_config.py — Parsed and hardcoded JD requirements for
"Senior AI Engineer — Founding Team at Redrob AI (Pune/Noida, 5-9 yrs)"

This file is derived from the released job_description.docx.
Hardcoding at parse time is intentional — the ranking step must run with
zero network calls, and LLM parsing happens during pre-computation only.
"""

JD_TEXT = """
Senior AI Engineer — Founding Team
Company: Redrob AI (Series A AI-native talent intelligence platform)
Location: Pune/Noida, India (Hybrid) | Open to relocation from Tier-1 Indian cities
Experience Required: 5–9 years (ideal: 6–8 years applied ML/AI at product companies)

ABSOLUTELY REQUIRED:
- Production experience with embeddings-based retrieval systems
  (sentence-transformers, OpenAI embeddings, BGE, E5, or similar)
- Production experience with vector databases / hybrid search
  (Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS)
- Strong Python (code quality matters)
- Hands-on experience designing evaluation frameworks for ranking systems
  (NDCG, MRR, MAP, offline-to-online correlation, A/B test interpretation)

NICE TO HAVE:
- LLM fine-tuning (LoRA, QLoRA, PEFT)
- Learning-to-rank models (XGBoost-based or neural)
- HR-tech / recruiting tech / marketplace experience
- Distributed systems / large-scale inference optimization
- Open-source contributions in AI/ML

EXPLICIT DISQUALIFIERS:
- Pure research environments without production deployment
- "AI experience" = only recent (<12mo) LangChain + OpenAI API wrappers
- No production code in last 18 months (architecture-only roles)
- Entire career at consulting firms (TCS/Infosys/Wipro/Accenture/Cognizant/Capgemini etc.)
  [Note: OK if prior product-company experience exists]
- Primary expertise in CV, speech, robotics WITHOUT NLP/IR exposure
- Title-chasers: switching every 1.5 years for title jumps

CULTURE / VIBE:
- Tilt toward "shipper" over "researcher"
- Async-first, writes a lot
- Disagrees openly, decides quickly
- Plans to stay 3+ years

IDEAL PROFILE (JD's own description):
- 6-8 years total, of which 4-5 in applied ML/AI at product companies (not services)
- Shipped at least one end-to-end ranking/search/recommendation system to real users
- Strong opinions on retrieval (hybrid vs dense), evaluation, LLM integration
- Located in or willing to relocate to Noida or Pune
- Active on Redrob platform (recently logged in, responsive to recruiters)
"""

# Structured extraction for use in scoring functions
JD_REQUIREMENTS = {
    "title": "Senior AI Engineer",
    "company": "Redrob AI",
    "locations_preferred": ["pune", "noida"],
    "locations_acceptable": ["hyderabad", "mumbai", "delhi", "bangalore", "bengaluru",
                              "chennai", "gurgaon", "gurugram", "kolkata", "ahmedabad"],
    "experience_years_min": 5,
    "experience_years_max": 9,
    "experience_years_ideal_min": 6,
    "experience_years_ideal_max": 8,
    "seniority": "senior",
    "employment_type": "full_time",
    "notice_preferred_days": 30,
    "company_stage": "series_a_startup",  # Implies cultural fit > pure research
    "product_vs_consulting": "product_preferred",

    # Skills the JD says are absolutely required
    "required_skills": [
        "embeddings", "sentence-transformers", "bge", "e5", "openai embeddings",
        "retrieval", "information retrieval", "semantic search",
        "vector database", "vector search",
        "faiss", "pinecone", "weaviate", "qdrant", "milvus",
        "opensearch", "elasticsearch", "hybrid search",
        "ranking", "ndcg", "mrr", "map", "evaluation",
        "python",
    ],

    # Skills the JD explicitly lists as nice-to-have
    "nice_to_have_skills": [
        "lora", "qlora", "peft", "fine-tuning",
        "xgboost", "learning to rank",
        "hr tech", "recruiting tech",
        "distributed systems", "large-scale inference",
        "open source",
    ],

    # Patterns that indicate disqualification
    "disqualifier_signals": {
        "pure_research_only": True,     # No production deployment in history
        "consulting_only_career": True, # All companies are consulting firms
        "anti_titles": [                # Current title in this set → very low score
            "marketing manager", "hr manager", "human resources",
            "sales executive", "sales manager", "accountant",
            "graphic designer", "content writer",
            "civil engineer", "mechanical engineer",
            "customer support", "customer service",
        ],
        "wrong_domain_primary": [       # Primary domain is CV/speech/robotics without NLP
            "computer vision only", "speech recognition only", "robotics only",
        ],
    },

    # Behavioral signals the JD explicitly mentions
    "behavioral_signals": {
        "active_on_platform": True,     # "Active on Redrob platform" mentioned explicitly
        "responsive_to_recruiters": True,
        "open_to_work": True,
    },
}
