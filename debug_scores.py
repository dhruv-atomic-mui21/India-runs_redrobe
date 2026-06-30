import json
import numpy as np
import faiss
import sys
from sentence_transformers import SentenceTransformer

sys.path.insert(0, '.')
from ranker.jd_config import JD_REQUIREMENTS
from ranker.config import WEIGHTS
from rank import embed_jd

print('JD Required Skills:')
print(JD_REQUIREMENTS['required_skills'])

cand_id = 'CAND_0074867'
cand_profile = None

try:
    with open('../[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/candidates.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            if cand_id in line:
                cand_profile = json.loads(line)
                break
except Exception as e:
    print('Failed to read candidates.jsonl:', e)

if cand_profile:
    print('\nCandidate Profile Summary:')
    print(f'Title: {cand_profile.get("profile", {}).get("headline", "")}')
    print('Skills:')
    for s in cand_profile.get('skills', []):
        print(f"  - {s.get('name')} (Level: {s.get('level')})")
else:
    print('Candidate not found.')

ids = json.load(open('artifacts/candidate_ids.json'))
idx = ids.index(cand_id)
features = np.load('artifacts/candidate_features.npz')
cols = list(features['cols'])
feats = features['features'][idx]

print('\nFeature Scores for', cand_id)
for i, c in enumerate(cols):
    print(f'{c:20s}: {feats[i]:.4f}')

model = SentenceTransformer('BAAI/bge-base-en-v1.5', device='cpu')
jd_emb = embed_jd(model)
emb = np.load('artifacts/embeddings.npy')
cand_emb = emb[idx]

sim = np.dot(cand_emb, jd_emb.T).item()
print(f'\nSemantic Score (cosine): {sim:.4f}')
print('Current Weights:', WEIGHTS)

score = (
    WEIGHTS['semantic'] * sim +
    WEIGHTS['structured_fit'] * feats[0] +
    WEIGHTS['skill_quality'] * feats[1] +
    WEIGHTS['availability'] * feats[2] +
    WEIGHTS['credibility'] * feats[3]
) * feats[4] * feats[5]
print(f'Re-calculated Final Score: {score:.4f}')
