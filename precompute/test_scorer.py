# -*- coding: utf-8 -*-
"""
Unit test: scorer components on sample_candidates.json
Run from redrob-ranker/ directory:
    python precompute/test_scorer.py
"""
import json
import sys
sys.path.insert(0, '.')

SAMPLE_PATH = r'../[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/sample_candidates.json'

with open(SAMPLE_PATH) as f:
    candidates = json.load(f)

print(f'Loaded {len(candidates)} sample candidates\n')

from ranker.feature_scorer import (
    structured_fit_score, skill_quality_score,
    availability_score, credibility_score, salary_fit_multiplier, extract_all_features
)
from ranker.honeypot import compute_honeypot_penalty
from ranker.config import WEIGHTS

# Test first 50 candidates
test_n = 50
results = []
for c in candidates[:test_n]:
    cid   = c['candidate_id']
    title = c['profile']['current_title']
    yoe   = c['profile']['years_of_experience']
    feats = extract_all_features(c)
    hp    = compute_honeypot_penalty(c)

    # Composite score (without semantic — set to 0.5 placeholder)
    sem_placeholder = 0.5
    composite = (
        WEIGHTS['semantic']       * sem_placeholder
      + WEIGHTS['structured_fit'] * feats['structured_fit']
      + WEIGHTS['skill_quality']  * feats['skill_quality']
      + WEIGHTS['availability']   * feats['availability']
      + WEIGHTS['credibility']    * feats['credibility']
    ) * feats['salary_mult'] * hp

    results.append((cid, title, yoe, feats, hp, composite))

# Print top-20 by composite score (for manual inspection)
results.sort(key=lambda x: -x[5])
print(f"{'Rank':>4}  {'CID':12}  {'Title':35}  {'YoE':>5}  {'Struct':>6}  {'Skill':>6}  {'Avail':>6}  {'Cred':>6}  {'HP':>5}  {'Score':>6}")
print('-' * 120)
for i, (cid, title, yoe, feats, hp, score) in enumerate(results[:20], 1):
    print(f"{i:>4}  {cid:12}  {title:35}  {yoe:>5.1f}  "
          f"{feats['structured_fit']:>6.3f}  "
          f"{feats['skill_quality']:>6.3f}  "
          f"{feats['availability']:>6.3f}  "
          f"{feats['credibility']:>6.3f}  "
          f"{hp:>5.2f}  "
          f"{score:>6.3f}")

print()

# Validate ranges
errors = []
for cid, title, yoe, feats, hp, score in results:
    for k, v in feats.items():
        if not (0.0 <= v <= 1.0):
            errors.append(f'{cid} {k}={v} out of range [0,1]')
    if not (0.0 <= hp <= 1.0):
        errors.append(f'{cid} hp_penalty={hp} out of range [0,1]')
    if not (0.0 <= score <= 1.01):  # slight tolerance
        errors.append(f'{cid} composite={score} out of range [0,1]')

if errors:
    print('❌ ERRORS:')
    for e in errors:
        print(f'  {e}')
else:
    print(f'[OK] All {test_n} candidates scored successfully - all values in [0.0, 1.0]')

# Check top-10 for sanity (should NOT be all wrong-domain titles)
top10_titles = [r[1].lower() for r in results[:10]]
bad_titles = {'marketing manager', 'hr manager', 'content writer', 'accountant',
              'graphic designer', 'civil engineer', 'mechanical engineer', 'sales executive'}
honeypot_in_top10 = [r for r in results[:10] if r[4] < 0.3]

print()
print('Top-10 titles:')
for i, (cid, title, yoe, feats, hp, score) in enumerate(results[:10], 1):
    flag = ' [ANTI-TITLE]' if title.lower() in bad_titles else ''
    flag += ' [HONEYPOT]' if hp < 0.3 else ''
    print(f'  #{i}: {title} (yoe={yoe:.1f}, hp={hp:.2f}){flag}')

if honeypot_in_top10:
    print(f'\n[WARNING]: {len(honeypot_in_top10)} suspected honeypots in top-10 (without semantic score)')
else:
    print('\n[OK] No honeypots in top-10 (structured features only - semantic will adjust final ranking)')
