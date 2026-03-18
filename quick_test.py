import json, numpy as np, torch
from transformers import AutoTokenizer, AutoModel

MODEL_PATH = '/home/turing/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-4B/snapshots/5cf2132abc99cad020ac570b19d031efec650f2b'
QUERY_INSTRUCTION = "Instruct: Given a financial regulatory query in Chinese, retrieve the most relevant document passage\nQuery: "

queries = json.load(open('golden_test_queries.json'))[:10]
corpus = json.load(open('financial_corpus.json'))
corpus_map = {c['chunk_id']: c for c in corpus}

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModel.from_pretrained(MODEL_PATH, trust_remote_code=True, torch_dtype=torch.float16, device_map='auto')
model.eval()

def encode(texts, is_query=False, batch_size=2):
    if is_query:
        texts = [QUERY_INSTRUCTION + t for t in texts]
    device = next(model.parameters()).device
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors='pt')
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs)
            emb = out.last_hidden_state[:, 0, :]
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            all_embs.append(emb.cpu().float().numpy())
    return np.vstack(all_embs)

# 取前10个query对应的GT文档 + 100个随机文档
gt_ids = [q['ground_truth_id'] for q in queries]
random_docs = [c for c in corpus if c['chunk_id'] not in set(gt_ids)][:100]
test_corpus = [corpus_map[gid] for gid in gt_ids] + random_docs

print(f'Test corpus size: {len(test_corpus)}')
corpus_embs = encode([c['text'] for c in test_corpus])
corpus_ids = [c['chunk_id'] for c in test_corpus]

query_texts = [q['query'] for q in queries]
query_embs = encode(query_texts, is_query=True)

sims = query_embs @ corpus_embs.T
ranked = np.argsort(-sims, axis=1)

hits1 = hits5 = 0
for i, q in enumerate(queries):
    gt_idx = corpus_ids.index(q['ground_truth_id'])
    top_ids = [corpus_ids[ranked[i, k]] for k in range(10)]
    rank = top_ids.index(q['ground_truth_id']) + 1 if q['ground_truth_id'] in top_ids else 999
    hit1 = rank <= 1
    hit5 = rank <= 5
    hits1 += hit1
    hits5 += hit5
    print(f'Q{i+1}: rank={rank} sim_gt={sims[i,gt_idx]:.4f} sim_top1={sims[i,ranked[i,0]]:.4f} {"HIT@1" if hit1 else "HIT@5" if hit5 else "MISS"}')

print(f'\nRecall@1: {hits1/len(queries):.2%}')
print(f'Recall@5: {hits5/len(queries):.2%}')
