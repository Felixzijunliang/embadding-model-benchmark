#!/usr/bin/env python3
"""
Embedding 模型 Benchmark
对比 Qwen3-Embedding-4B 原生(fp16) vs INT8 量化 的检索质量
指标: Recall@1, Recall@5, Recall@10, MRR@10
"""
import json
import time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from typing import List, Dict
from tqdm import tqdm

MODEL_PATH = "/home/turing/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-4B/snapshots/5cf2132abc99cad020ac570b19d031efec650f2b"
QUERIES_FILE = "golden_test_queries.json"
CORPUS_FILE = "financial_corpus.json"
BATCH_SIZE = 8
MAX_LENGTH = 512


def load_data():
    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        queries = json.load(f)
    with open(CORPUS_FILE, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    return queries, corpus


QUERY_INSTRUCTION = "Instruct: Given a financial regulatory query in Chinese, retrieve the most relevant document passage\nQuery: "


def encode_texts(model, tokenizer, texts: List[str], batch_size: int = BATCH_SIZE,
                 device_map=None, is_query: bool = False) -> np.ndarray:
    all_embeddings = []
    first_device = next(model.parameters()).device
    # 查询加指令前缀
    if is_query:
        texts = [QUERY_INSTRUCTION + t for t in texts]
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )
        inputs = {k: v.to(first_device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            embeddings = outputs.last_hidden_state[:, 0, :]
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            all_embeddings.append(embeddings.cpu().float().numpy())
    return np.vstack(all_embeddings)


def compute_metrics(queries, corpus, query_embeddings, corpus_embeddings, corpus_ids):
    """计算 Recall@1/5/10 和 MRR@10"""
    id_to_idx = {cid: idx for idx, cid in enumerate(corpus_ids)}

    recall_at = {1: 0, 5: 0, 10: 0}
    mrr = 0.0
    valid = 0

    # 批量计算相似度
    sim_matrix = query_embeddings @ corpus_embeddings.T  # (num_queries, num_corpus)

    for i, q in enumerate(queries):
        gt_id = q["ground_truth_id"]
        if gt_id not in id_to_idx:
            continue
        gt_idx = id_to_idx[gt_id]
        valid += 1

        scores = sim_matrix[i]
        ranked = np.argsort(-scores)

        rank = np.where(ranked == gt_idx)[0][0] + 1  # 1-indexed

        for k in [1, 5, 10]:
            if rank <= k:
                recall_at[k] += 1

        if rank <= 10:
            mrr += 1.0 / rank

    return {
        "Recall@1":  recall_at[1]  / valid,
        "Recall@5":  recall_at[5]  / valid,
        "Recall@10": recall_at[10] / valid,
        "MRR@10":    mrr           / valid,
        "valid_queries": valid,
    }


def run_benchmark(quantization: str):
    """
    quantization: 'fp16' | 'int8'
    """
    print(f"\n{'='*60}")
    print(f"模式: {quantization.upper()}")
    print(f"{'='*60}")

    # 加载模型
    print("加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    print(f"加载模型 ({quantization})...")
    t0 = time.time()
    if quantization == "fp16":
        model = AutoModel.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        device_map = "auto"
    elif quantization == "int8":
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModel.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            quantization_config=bnb_config,
            device_map="auto"
        )
        device_map = "auto"
    else:
        raise ValueError(f"未知量化模式: {quantization}")

    model.eval()
    load_time = time.time() - t0
    print(f"模型加载耗时: {load_time:.1f}s")

    # 显存统计
    for i in range(torch.cuda.device_count()):
        used = torch.cuda.memory_allocated(i) / 1024**3
        total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"GPU {i} 显存: {used:.2f}GB / {total:.2f}GB")

    # 加载数据
    queries, corpus = load_data()
    corpus_texts = [c["text"] for c in corpus]
    corpus_ids   = [c["chunk_id"] for c in corpus]
    query_texts  = [q["query"] for q in queries]

    # 编码语料库
    print(f"编码语料库 ({len(corpus_texts)} 条)...")
    t0 = time.time()
    corpus_embeddings = encode_texts(model, tokenizer, corpus_texts, device_map=device_map)
    corpus_time = time.time() - t0
    print(f"语料库编码耗时: {corpus_time:.1f}s ({corpus_time/len(corpus_texts)*1000:.1f}ms/条)")

    # 编码查询（加指令前缀）
    print(f"编码查询 ({len(query_texts)} 条)...")
    t0 = time.time()
    query_embeddings = encode_texts(model, tokenizer, query_texts, batch_size=16, device_map=device_map, is_query=True)
    query_time = time.time() - t0
    print(f"查询编码耗时: {query_time:.1f}s ({query_time/len(query_texts)*1000:.1f}ms/条)")

    # 计算指标
    print("计算检索指标...")
    metrics = compute_metrics(queries, corpus, query_embeddings, corpus_embeddings, corpus_ids)

    print(f"\n--- 结果 ({quantization.upper()}) ---")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f} ({v*100:.2f}%)")
        else:
            print(f"  {k}: {v}")

    # 释放显存
    del model
    torch.cuda.empty_cache()

    return metrics


def main():
    import os
    os.chdir("/home/turing/embedding_model_bench_mark")

    results = {}

    # 先跑 fp16
    results["fp16"] = run_benchmark("fp16")

    # 再跑 int8
    results["int8"] = run_benchmark("int8")

    # 对比
    print(f"\n{'='*60}")
    print("对比结果")
    print(f"{'='*60}")
    print(f"{'指标':<15} {'FP16':>10} {'INT8':>10} {'差异':>10}")
    print("-" * 50)
    for metric in ["Recall@1", "Recall@5", "Recall@10", "MRR@10"]:
        fp16_v = results["fp16"][metric]
        int8_v = results["int8"][metric]
        diff = int8_v - fp16_v
        print(f"{metric:<15} {fp16_v*100:>9.2f}% {int8_v*100:>9.2f}% {diff*100:>+9.2f}%")


if __name__ == "__main__":
    main()
