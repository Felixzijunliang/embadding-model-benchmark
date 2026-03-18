import json, numpy as np, torch, random
from transformers import AutoTokenizer, AutoModel

MODEL_PATH = '/home/turing/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-4B/snapshots/5cf2132abc99cad020ac570b19d031efec650f2b'

queries = json.load(open('golden_test_queries.json'))
corpus = json.load(open('financial_corpus.json'))

# 取第一条query做诊断
q = queries[0]
print(f'Query: {q["query"]}')
print(f'GT ID: {q["ground_truth_id"]}')
gt = next(c for c in corpus if c['chunk_id'] == q['ground_truth_id'])
print(f'GT text: {gt["text"][:120]}...')

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModel.from_pretrained(MODEL_PATH, trust_remote_code=True, torch_dtype=torch.float16, device_map='auto')
model.eval()

def encode(texts):
    device = next(model.parameters()).device
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors='pt')
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
        emb = out.last_hidden_state[:, 0, :]
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    return emb.cpu().float().numpy()

q_emb = encode([q['query']])
gt_emb = encode([gt['text']])
sim = float((q_emb @ gt_emb.T)[0, 0])
print(f'\nQuery-GT cosine similarity: {sim:.4f}')

# 随机取10条其他文本比较
others = random.sample([c for c in corpus if c['chunk_id'] != q['ground_truth_id']], 10)
other_embs = encode([c['text'] for c in others])
other_sims = (q_emb @ other_embs.T)[0]
print(f'Random others similarity (mean): {other_sims.mean():.4f}')
print(f'Random others similarity (max):  {other_sims.max():.4f}')
print(f'GT rank would be beaten by {(other_sims > sim).sum()} out of 10 random docs')

# 全量检索前5
print('\n编码全量语料前50条做快速排名测试...')
sample_corpus = corpus[:50] + [gt]
sample_texts = [c['text'] for c in sample_corpus]
sample_ids = [c['chunk_id'] for c in sample_corpus]
sample_embs = encode(sample_texts)
sims = (q_emb @ sample_embs.T)[0]
ranked = np.argsort(-sims)
print('Top 5 results:')
for rank, idx in enumerate(ranked[:5], 1):
    is_gt = '<<GT>>' if sample_ids[idx] == q['ground_truth_id'] else ''
    print(f'  [{rank}] sim={sims[idx]:.4f} {is_gt} {sample_texts[idx][:80]}...')
