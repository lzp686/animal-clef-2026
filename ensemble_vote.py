"""
Animal-CLEF 2026 — Ensemble Voting Script
==========================================
支持多种投票策略，根据各文件 LB 分数进行加权。
文件名格式示例：0.33152.csv（分数越高越好）

用法：
    python ensemble_vote.py

输出：
    submission_ensemble_<策略名>.csv
"""

import os
import glob
import pandas as pd
import numpy as np
from collections import defaultdict, Counter

# ─────────────────────────────────────────────
# 📁 配置区：修改这里
# ─────────────────────────────────────────────
SUBMISSION_DIR = r"D:\lzp\code\kaggle\zip\zip\submission"   # 你的 csv 目录
OUTPUT_DIR     = r"D:\lzp\code\kaggle\zip\zip\submission"   # 输出目录（默认同目录）

# 分数越高越好（True）还是越低越好（False）
HIGHER_IS_BETTER = True

# 只使用分数在 TOP-N 的文件（None = 全部使用）
TOP_N = None   # 例如设为 5 表示只用最好的5个文件

# 加权策略：'score'（用分数本身）| 'rank'（用排名倒数）| 'uniform'（等权）
WEIGHT_MODE = "score"

# 最小一致性阈值：某 image 至少有多少比例的模型同意，才确认该答案
# （0~1，设为 0 表示纯多数票）
CONFIDENCE_THRESHOLD = 0.0

# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────

def parse_score_from_filename(path: str) -> float | None:
    """从文件名中提取分数，忽略无法解析的文件。"""
    name = os.path.splitext(os.path.basename(path))[0]
    # 去掉可能的后缀标记，如 '0.19401_baseline' → 0.19401
    name = name.split("_")[0]
    try:
        return float(name)
    except ValueError:
        return None


def load_submissions(submission_dir: str, top_n=None) -> list[dict]:
    """
    加载目录下所有可识别的 submission CSV 文件。
    返回 list of dict: [{'path', 'score', 'weight', 'df'}, ...]
    """
    paths = glob.glob(os.path.join(submission_dir, "*.csv"))
    entries = []
    for p in paths:
        score = parse_score_from_filename(p)
        if score is None:
            print(f"  ⚠️  跳过（无法解析分数）: {os.path.basename(p)}")
            continue
        entries.append({"path": p, "score": score})

    # 按分数排序（好→差）
    entries.sort(key=lambda e: e["score"], reverse=HIGHER_IS_BETTER)

    if top_n:
        entries = entries[:top_n]

    print(f"\n📂 加载 {len(entries)} 个文件（{'高分优先' if HIGHER_IS_BETTER else '低分优先'}）：")
    for i, e in enumerate(entries):
        print(f"  [{i+1:2d}] score={e['score']:.5f}  {os.path.basename(e['path'])}")

    # 计算权重
    scores = np.array([e["score"] for e in entries])
    if WEIGHT_MODE == "uniform":
        weights = np.ones(len(scores))
    elif WEIGHT_MODE == "rank":
        # 排名越靠前（分数越好），权重越大
        ranks = np.arange(len(scores), 0, -1, dtype=float)
        weights = ranks / ranks.sum()
    else:  # 'score'
        # 直接用归一化后的分数作为权重
        w = scores if HIGHER_IS_BETTER else (1.0 / (scores + 1e-9))
        weights = w / w.sum()

    for i, e in enumerate(entries):
        e["weight"] = float(weights[i])

    # 读取 DataFrame
    for e in entries:
        df = pd.read_csv(e["path"])
        # 兼容 image_id / id 两种列名
        if "image_id" not in df.columns and "id" in df.columns:
            df = df.rename(columns={"id": "image_id"})
        e["df"] = df

    return entries


# ─────────────────────────────────────────────
# 策略 1：加权多数投票（每个模型用其权重投票）
# ─────────────────────────────────────────────

def weighted_majority_vote(entries: list[dict]) -> pd.DataFrame:
    """
    每个模型对每张图片用其权重为某个 cluster 投票，
    票数最多的 cluster 胜出。
    """
    # 汇总：image_id → {cluster: weight_sum}
    vote_map: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for e in entries:
        df, w = e["df"], e["weight"]
        for _, row in df.iterrows():
            vote_map[row["image_id"]][row["cluster"]] += w

    results = []
    for img_id, cluster_votes in vote_map.items():
        total_w = sum(cluster_votes.values())
        best_cluster = max(cluster_votes, key=cluster_votes.get)
        best_ratio   = cluster_votes[best_cluster] / total_w
        results.append({
            "image_id":   img_id,
            "cluster":    best_cluster,
            "confidence": round(best_ratio, 4),
        })

    df_out = pd.DataFrame(results).sort_values("image_id").reset_index(drop=True)
    return df_out


# ─────────────────────────────────────────────
# 策略 2：Best-Model 兜底投票
# （多数一致 → 用多数结果；否则 → 用最佳模型的答案）
# ─────────────────────────────────────────────

def best_model_fallback_vote(entries: list[dict],
                              consensus_ratio: float = 0.6) -> pd.DataFrame:
    """
    若 ≥ consensus_ratio 的模型（按数量）同意某 cluster，
    则采纳该 cluster；否则使用排名第 1 的模型（entries[0]）的答案。
    """
    best_df = entries[0]["df"].set_index("image_id")
    n_models = len(entries)

    # 收集每张图每个 cluster 被多少模型选中
    vote_count: dict[int, Counter] = defaultdict(Counter)
    for e in entries:
        for _, row in e["df"].iterrows():
            vote_count[row["image_id"]][row["cluster"]] += 1

    results = []
    for img_id, counter in vote_count.items():
        best_cluster, best_cnt = counter.most_common(1)[0]
        ratio = best_cnt / n_models
        if ratio >= consensus_ratio:
            final_cluster = best_cluster
            method = "consensus"
        else:
            final_cluster = best_df.loc[img_id, "cluster"]
            method = "best_model"
        results.append({
            "image_id":   img_id,
            "cluster":    final_cluster,
            "ratio":      round(ratio, 4),
            "method":     method,
        })

    df_out = pd.DataFrame(results).sort_values("image_id").reset_index(drop=True)
    print(f"\n  best_model_fallback — consensus比例: "
          f"{(df_out['method']=='consensus').mean():.1%}")
    return df_out


# ─────────────────────────────────────────────
# 策略 3：分层投票（模拟 nina2025 notebook 的 h-blend）
# 高置信度用多数票，低置信度用最佳模型
# ─────────────────────────────────────────────

def hierarchical_vote(entries: list[dict],
                      high_conf_threshold: float = 0.7,
                      mid_conf_threshold:  float = 0.5) -> pd.DataFrame:
    """
    三层决策：
      - 高置信（≥high_conf_threshold）：多数投票
      - 中置信（≥mid_conf_threshold）：加权投票
      - 低置信（<mid_conf_threshold）：最佳模型答案
    """
    best_df  = entries[0]["df"].set_index("image_id")
    n_models = len(entries)

    vote_map:   dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    count_map:  dict[int, Counter]          = defaultdict(Counter)

    for e in entries:
        w = e["weight"]
        for _, row in e["df"].iterrows():
            img_id, cluster = row["image_id"], row["cluster"]
            vote_map[img_id][cluster]   += w
            count_map[img_id][cluster]  += 1

    results = []
    for img_id in vote_map:
        # 按计数找最多票的 cluster
        top_cluster_cnt, top_cnt = count_map[img_id].most_common(1)[0]
        ratio_cnt = top_cnt / n_models

        # 按加权找最多权重的 cluster
        top_cluster_w = max(vote_map[img_id], key=vote_map[img_id].get)
        total_w = sum(vote_map[img_id].values())
        ratio_w = vote_map[img_id][top_cluster_w] / total_w

        if ratio_cnt >= high_conf_threshold:
            final_cluster = top_cluster_cnt
            tier = "high"
        elif ratio_w >= mid_conf_threshold:
            final_cluster = top_cluster_w
            tier = "mid"
        else:
            final_cluster = best_df.loc[img_id, "cluster"]
            tier = "low"

        results.append({
            "image_id": img_id,
            "cluster":  final_cluster,
            "tier":     tier,
            "ratio":    round(ratio_cnt, 4),
        })

    df_out = pd.DataFrame(results).sort_values("image_id").reset_index(drop=True)
    tier_dist = df_out["tier"].value_counts()
    print(f"\n  hierarchical_vote — tier分布:\n{tier_dist.to_string()}")
    return df_out


# ─────────────────────────────────────────────
# 策略 4：Top-K 精英投票（只用最好的 K 个模型）
# ─────────────────────────────────────────────

def topk_vote(entries: list[dict], k: int = 3) -> pd.DataFrame:
    """只使用前 K 个（最高分）模型进行加权多数投票。"""
    top_entries = entries[:k]
    print(f"\n  topk_vote — 使用前 {k} 个模型")
    return weighted_majority_vote(top_entries)


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

def save(df_out: pd.DataFrame, name: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # 只保留提交需要的两列
    sub = df_out[["image_id", "cluster"]].copy()
    path = os.path.join(OUTPUT_DIR, f"submission_ensemble_{name}.csv")
    sub.to_csv(path, index=False)
    print(f"  ✅ 已保存: {path}  (shape={sub.shape})")


def analyse_disagreement(entries: list[dict]):
    """打印各模型之间的分歧率，帮助判断多样性。"""
    n = len(entries)
    if n < 2:
        return
    print("\n📊 模型两两分歧率（越高 → 越多样）：")
    base = entries[0]["df"].set_index("image_id")["cluster"]
    for e in entries[1:]:
        other = e["df"].set_index("image_id")["cluster"]
        diff = (base != other).mean()
        print(f"  {os.path.basename(entries[0]['path'])[:-4]}  vs  "
              f"{os.path.basename(e['path'])[:-4]}:  {diff:.1%} 不同")


def main():
    print("=" * 60)
    print("   Animal-CLEF 2026  Ensemble Voting")
    print("=" * 60)

    entries = load_submissions(SUBMISSION_DIR, top_n=TOP_N)
    if not entries:
        print("❌ 未找到任何可用的 CSV 文件，请检查路径。")
        return

    analyse_disagreement(entries)

    # ── 策略 1：加权多数投票 ──────────────────────────
    print("\n\n▶ 策略 1: 加权多数投票 (weighted_majority_vote)")
    df1 = weighted_majority_vote(entries)
    print(f"  置信度分布:\n{df1['confidence'].describe().round(4).to_string()}")
    save(df1, "weighted_majority")

    # ── 策略 2：Best-Model 兜底（60% 一致性阈值）───────
    print("\n\n▶ 策略 2: Best-Model 兜底投票 (best_model_fallback, ratio=0.6)")
    df2 = best_model_fallback_vote(entries, consensus_ratio=0.6)
    save(df2, "best_model_fallback_60")

    # ── 策略 2b：更宽松阈值（50%）────────────────────
    print("\n\n▶ 策略 2b: Best-Model 兜底投票 (best_model_fallback, ratio=0.5)")
    df2b = best_model_fallback_vote(entries, consensus_ratio=0.5)
    save(df2b, "best_model_fallback_50")

    # ── 策略 3：分层投票 ──────────────────────────────
    print("\n\n▶ 策略 3: 分层投票 (hierarchical_vote)")
    df3 = hierarchical_vote(entries, high_conf_threshold=0.7, mid_conf_threshold=0.5)
    save(df3, "hierarchical")

    # ── 策略 4：Top-3 精英投票 ────────────────────────
    k = min(3, len(entries))
    print(f"\n\n▶ 策略 4: Top-{k} 精英加权投票 (topk_vote)")
    df4 = topk_vote(entries, k=k)
    save(df4, f"top{k}_weighted")

    # ── 策略 5：Top-5 精英投票 ────────────────────────
    if len(entries) >= 5:
        print(f"\n\n▶ 策略 5: Top-5 精英加权投票 (topk_vote)")
        df5 = topk_vote(entries, k=5)
        save(df5, "top5_weighted")

    print("\n" + "=" * 60)
    print("✅ 全部策略执行完毕！")
    print("=" * 60)

    # ── 快速对比最佳模型 vs 各策略的差异率 ──────────────
    print("\n📊 各策略 vs 最佳单模型 的预测差异率：")
    best_single = entries[0]["df"].set_index("image_id")["cluster"]
    for tag, df_out in [
        ("weighted_majority", df1),
        ("best_model_fallback_60", df2),
        ("best_model_fallback_50", df2b),
        ("hierarchical", df3),
        (f"top{k}_weighted", df4),
    ]:
        ens = df_out.set_index("image_id")["cluster"]
        common_idx = best_single.index.intersection(ens.index)
        diff = (best_single[common_idx] != ens[common_idx]).mean()
        print(f"  {tag:<35}  {diff:.2%} 差异")


if __name__ == "__main__":
    main()
