import json, numpy as np, torch
from transformers import AutoTokenizer, AutoModel

MODEL_PATH = '/home/turing/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-4B/snapshots/5cf2132abc99cad020ac570b19d031efec650f2b'
QUERY_INSTRUCTION = "Instruct: Given a financial regulatory query in Chinese, retrieve the most relevant document passage\nQuery: "

queries = json.load(open('golden_test_queries.json'))[:5]
corpus = json.load(open('financial_corpus.json'))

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

# 只用前200条语料做测试
test_corpus = corpus[:200]
corpus_embs = encode([c['text'] for c in test_corpus], batch_size=2)
query_embs = encode([q['query'] for q in queries], is_query=True, batch_size=2)

sims = query_embs @ corpus_embs.T  # (5, 200)

# 找出对所有query都高分的文档
mean_sims = sims.mean(axis=0)
top5_idx = np.argsort(-mean_sims)[:5]
print('与所有query平均相似度最高的文档:')
for idx in top5_idx:
    print(f'  idx={idx} mean_sim={mean_sims[idx]:.4f} id={test_corpus[idx]["chunk_id"]}')
    print(f'  text: {test_corpus[idx]["text"][:150]}')
    print()

# 第一个query的top5
print('Q1 top5结果:')
ranked = np.argsort(-sims[0])
for k in range(5):
    idx = ranked[k]
    print(f'  [{k+1}] sim={sims[0,idx]:.4f} text: {test_corpus[idx]["text"][:100]}')
