"""
Animal-CLEF 2026 — 进阶提分策略
================================
覆盖上一个脚本没有的新方法：
  策略 D: 大 Cluster 主动分裂（修 Precision）
  策略 E: Per-image 最优模型选择（逐图挑最可信的模型）
  策略 F: 贪心 Singleton 合并（比 co-occurrence 更细粒度）
  策略 G: 模型权重优化搜索（网格 + 随机搜索）
  策略 H: 双模型 Bipartite 对齐后投票（正确处理 cluster ID 不一致）
  策略 I: Cluster 可信度排序 + 选择性替换
"""

import os, glob, itertools
import pandas as pd
import numpy as np
from collections import defaultdict, Counter
import random

# ─────────────────────────────────────────────
SUBMISSION_DIR   = r"D:\lzp\code\kaggle\zip\zip\submission"
OUTPUT_DIR       = r"D:\lzp\code\kaggle\zip\zip\submission"
HIGHER_IS_BETTER = True
# ─────────────────────────────────────────────


def parse_score(path):
    name = os.path.splitext(os.path.basename(path))[0].split("_")[0]
    try:    return float(name)
    except: return None


def load_all(submission_dir):
    paths   = glob.glob(os.path.join(submission_dir, "*.csv"))
    entries = []
    for p in paths:
        s = parse_score(p)
        if s is None:
            continue
        df = pd.read_csv(p)
        if "image_id" not in df.columns and "id" in df.columns:
            df = df.rename(columns={"id": "image_id"})
        entries.append({"path": p, "score": s, "df": df,
                        "name": os.path.basename(p)})
    entries.sort(key=lambda e: e["score"], reverse=HIGHER_IS_BETTER)
    scores  = np.array([e["score"] for e in entries])
    weights = scores / scores.sum()
    for e, w in zip(entries, weights):
        e["weight"] = float(w)
    print(f"加载 {len(entries)} 个文件  最优: {entries[0]['score']}")
    return entries


def save(df, tag):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"submission_adv_{tag}.csv")
    sub  = df[["image_id", "cluster"]].sort_values("image_id")
    sub.to_csv(path, index=False)
    sz    = sub["cluster"].value_counts()
    pairs = sum(s*(s-1)//2 for s in sz)
    print(f"  ✅ {os.path.basename(path)}  "
          f"clusters={len(sz)}, singletons={(sz==1).sum()}, pairs={pairs:,}")
    return path


# ─────────────────────────────────────────────────────────────────
# 工具：伪 F1（pairwise）用于本地估分（无 GT 时当参考）
# ─────────────────────────────────────────────────────────────────

def pairwise_pairs(df):
    """返回该 submission 中所有 same-cluster 的图片对集合"""
    pairs = set()
    for _, grp in df.groupby("cluster")["image_id"]:
        imgs = sorted(grp.tolist())
        for a, b in itertools.combinations(imgs, 2):
            pairs.add((a, b))
    return pairs


def pseudo_f1(df_pred, df_ref):
    """
    无 GT 时，用另一份高分 submission 作为 "伪 GT" 估算 pairwise F1。
    只能评估相对变化方向，不代表真实 LB 分数。
    """
    p = pairwise_pairs(df_pred)
    r = pairwise_pairs(df_ref)
    if not p or not r:
        return 0.0
    tp        = len(p & r)
    precision = tp / len(p) if p else 0
    recall    = tp / len(r) if r else 0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ─────────────────────────────────────────────────────────────────
# 策略 D: 大 Cluster 主动分裂
# 原理：对 cluster_8 这类大 cluster，统计每张图在其他模型中被分配到
#       哪些 cluster。若该图在其他模型中的"主流 cluster"与当前 cluster
#       不同，且置信度足够高，则从大 cluster 中移出并重新归类。
# ─────────────────────────────────────────────────────────────────

def split_large_clusters(entries, min_cluster_size=20, split_conf=0.5):
    """
    对最优模型中 size >= min_cluster_size 的 cluster，逐图检查跨模型一致性。
    若该图在其他模型中有 >= split_conf 比例被分到"别的 cluster"，
    则按其他模型的多数意见重新赋值。
    """
    print(f"\n▶ 策略 D: 大 Cluster 分裂  (size≥{min_cluster_size}, conf={split_conf})")
    best_df    = entries[0]["df"].copy()
    other      = entries[1:]
    n_other    = len(other)
    sz         = best_df["cluster"].value_counts()
    big_names  = sz[sz >= min_cluster_size].index.tolist()
    print(f"  目标 cluster: {big_names}")

    # 建立 image_id → cluster 的查找表（其他模型）
    lookup = [e["df"].set_index("image_id")["cluster"].to_dict() for e in other]

    moved = 0
    for cname in big_names:
        imgs = best_df[best_df["cluster"] == cname]["image_id"].tolist()
        for img_id in imgs:
            votes = Counter()
            for lk in lookup:
                c = lk.get(img_id)
                if c and c != cname:
                    votes[c] += 1

            if not votes:
                continue
            top_c, top_cnt = votes.most_common(1)[0]
            if top_cnt / n_other >= split_conf:
                idx = best_df[best_df["image_id"] == img_id].index
                best_df.loc[idx, "cluster"] = top_c
                moved += 1

    print(f"  从大 cluster 中移出 {moved} 张图")
    save(best_df, f"split_large_c{int(split_conf*100)}")
    return best_df


# ─────────────────────────────────────────────────────────────────
# 策略 E: Per-image 最优模型选择
# 原理：对每张图，分别计算 15 个模型给出的 cluster 被其他14个模型
#       "认可"的比例（认可 = 其他模型也把该图放在同一个 cluster）。
#       选认可率最高的模型的答案作为该图的最终 cluster。
# ─────────────────────────────────────────────────────────────────

def per_image_best_model(entries):
    """
    对每张图，遍历所有模型的 cluster 分配，
    用其他模型对该分配的"支持票"（同 cluster 内有多少图 id 一致）来打分，
    选得分最高的模型的分配。
    """
    print("\n▶ 策略 E: Per-image 最优模型选择")
    all_ids = entries[0]["df"]["image_id"].tolist()

    # 预处理：每个模型 image_id → cluster，cluster → set of image_ids
    model_img2c = []
    model_c2imgs = []
    for e in entries:
        i2c = e["df"].set_index("image_id")["cluster"].to_dict()
        c2i = defaultdict(set)
        for img, c in i2c.items():
            c2i[c].add(img)
        model_img2c.append(i2c)
        model_c2imgs.append(c2i)

    results = []
    for img_id in all_ids:
        best_score = -1
        best_c     = None

        for m_idx, (i2c, c2i) in enumerate(zip(model_img2c, model_c2imgs)):
            c        = i2c.get(img_id)
            if c is None:
                continue
            # 该 cluster 的其他成员
            members  = c2i[c] - {img_id}
            if not members:
                # singleton：用其他模型对该图的认可率打分
                score = 0
            else:
                # 统计其他模型中有多少张成员图片也在同一 cluster
                score = 0
                for other_idx, other_i2c in enumerate(model_img2c):
                    if other_idx == m_idx:
                        continue
                    other_c = other_i2c.get(img_id)
                    if other_c is None:
                        continue
                    other_members = model_c2imgs[other_idx][other_c]
                    overlap = len(members & other_members)
                    score  += overlap / max(len(members), len(other_members))

            if score > best_score:
                best_score = score
                best_c     = c

        results.append({"image_id": img_id,
                        "cluster":  best_c or entries[0]["df"].set_index("image_id")["cluster"][img_id]})

    df_out = pd.DataFrame(results)
    save(df_out, "per_image_best_model")
    return df_out


# ─────────────────────────────────────────────────────────────────
# 策略 F: 贪心 Singleton 合并
# 原理：对最优模型中的 singleton 图片，在其他模型的分配中找到
#       "最常和它同 cluster 的图片集合"，如果该集合在最优模型中
#       已经属于某个 cluster，则把 singleton 并入该 cluster。
#       比 co-occurrence 更直接：不需要设置全局阈值。
# ─────────────────────────────────────────────────────────────────

def greedy_singleton_merge(entries, min_support=2):
    """
    min_support: 至少有多少个模型把该 singleton 与某个 cluster 的成员放一起，
                 才执行合并。
    """
    print(f"\n▶ 策略 F: 贪心 Singleton 合并  (min_support={min_support})")
    best_df = entries[0]["df"].copy()
    best_sz = best_df["cluster"].value_counts()
    sing_names = set(best_sz[best_sz == 1].index)
    sing_df    = best_df[best_df["cluster"].isin(sing_names)]
    sing_imgs  = sing_df["image_id"].tolist()

    best_img2c = best_df.set_index("image_id")["cluster"].to_dict()
    best_c2img = defaultdict(set)
    for img, c in best_img2c.items():
        best_c2img[c].add(img)

    other = entries[1:]

    merged = 0
    for img_id in sing_imgs:
        # 在其他模型中，找和该图同 cluster 的图片
        neighbor_votes = Counter()   # cluster_name_in_best_model → vote_count
        for e in other:
            row = e["df"][e["df"]["image_id"] == img_id]
            if row.empty:
                continue
            c_other = row.iloc[0]["cluster"]
            # 该 cluster 在该模型中的其他成员
            members_other = e["df"][e["df"]["cluster"] == c_other]["image_id"].tolist()
            members_other = [m for m in members_other if m != img_id]
            # 这些成员在最优模型中属于哪个 cluster？
            for m in members_other:
                bc = best_img2c.get(m)
                if bc and bc not in sing_names:   # 只并入非 singleton cluster
                    neighbor_votes[bc] += 1

        if not neighbor_votes:
            continue
        top_c, top_cnt = neighbor_votes.most_common(1)[0]
        if top_cnt >= min_support:
            idx = best_df[best_df["image_id"] == img_id].index
            best_df.loc[idx, "cluster"] = top_c
            # 更新追踪表
            old_c = best_img2c[img_id]
            best_img2c[img_id] = top_c
            best_c2img[old_c].discard(img_id)
            best_c2img[top_c].add(img_id)
            merged += 1

    print(f"  合并 {merged} 个 singleton 图片")
    save(best_df, f"greedy_merge_sup{min_support}")
    return best_df


# ─────────────────────────────────────────────────────────────────
# 策略 G: 模型权重优化搜索（用伪 F1 打分）
# 原理：上一个脚本用分数本身当权重，但分数之间的 gap 可能非线性。
#       这里用随机搜索在权重空间里找更好的加权组合，
#       用最优模型的 pairs 作为"伪 GT"来估算 F1 变化方向。
# ─────────────────────────────────────────────────────────────────

def weighted_vote_with_w(entries, weights, all_ids):
    """用给定权重做加权多数投票，返回 DataFrame"""
    vote_map = defaultdict(lambda: defaultdict(float))
    for e, w in zip(entries, weights):
        for _, row in e["df"].iterrows():
            vote_map[row["image_id"]][row["cluster"]] += w
    results = [{"image_id": img_id,
                "cluster":  max(cv, key=cv.get)}
               for img_id, cv in vote_map.items()]
    return pd.DataFrame(results)


def weight_search(entries, n_random=200, top_k_models=6):
    """
    只在 top_k_models 个最优模型中搜索权重组合，
    用最优模型的 pairwise pairs 作伪 GT 评分。
    """
    print(f"\n▶ 策略 G: 权重随机搜索  (n={n_random}, top_k={top_k_models})")
    top     = entries[:top_k_models]
    ref_df  = entries[0]["df"]          # 伪 GT
    all_ids = ref_df["image_id"].tolist()
    ref_pairs = pairwise_pairs(ref_df)

    best_score = -1
    best_w     = None
    random.seed(42)
    np.random.seed(42)

    # 先测试均匀权重和分数权重
    candidates = [
        np.ones(len(top)) / len(top),                          # 均匀
        np.array([e["weight"] for e in top]),                  # 分数权重
        np.array([e["score"]**2 for e in top]),                # 平方权重（更强调最优模型）
    ]
    # 随机 Dirichlet 采样
    for _ in range(n_random):
        alpha = np.random.exponential(1, len(top))             # 非对称 Dirichlet
        w     = np.random.dirichlet(alpha)
        candidates.append(w)

    for w in candidates:
        w = np.array(w, dtype=float)
        w /= w.sum()
        df_pred = weighted_vote_with_w(top, w, all_ids)
        score   = pseudo_f1(df_pred, ref_df)
        if score > best_score:
            best_score = score
            best_w     = w.copy()

    print(f"  最优伪 F1: {best_score:.6f}")
    print(f"  最优权重: {[f'{w:.4f}' for w in best_w]}")
    for e, w in zip(top, best_w):
        print(f"    {e['score']:.5f}  weight={w:.4f}")

    df_best = weighted_vote_with_w(top, best_w, all_ids)
    save(df_best, f"weight_search_top{top_k_models}")
    return df_best, best_w


# ─────────────────────────────────────────────────────────────────
# 策略 H: 双模型 Bipartite 对齐后合并
# 原理：用匈牙利算法（或贪心）将模型 B 的 cluster label 映射到
#       模型 A 的 cluster label 空间（最大化 image overlap），
#       对齐后再合并两个模型的预测。
#       解决了"不同模型 cluster ID 含义不一致"的根本问题。
# ─────────────────────────────────────────────────────────────────

def align_clusters_greedy(df_a, df_b):
    """
    贪心对齐：找到 df_b 中每个 cluster 在 df_a 中最对应的 cluster，
    返回 b_cluster → a_cluster 的映射字典。
    """
    a_c2imgs = defaultdict(set)
    for _, row in df_a.iterrows():
        a_c2imgs[row["cluster"]].add(row["image_id"])

    b_c2imgs = defaultdict(set)
    for _, row in df_b.iterrows():
        b_c2imgs[row["cluster"]].add(row["image_id"])

    mapping = {}
    used_a  = {}    # a_cluster → b_cluster it's already matched to

    # 对 b 中每个 cluster，找 image overlap 最大的 a cluster
    b_clusters = sorted(b_c2imgs.keys(),
                        key=lambda c: len(b_c2imgs[c]), reverse=True)
    for bc in b_clusters:
        b_imgs   = b_c2imgs[bc]
        best_ac  = None
        best_ov  = -1
        for ac, a_imgs in a_c2imgs.items():
            ov = len(b_imgs & a_imgs)
            if ov > best_ov:
                best_ov = ov
                best_ac = ac
        if best_ov > 0:
            mapping[bc] = best_ac
        else:
            mapping[bc] = bc   # 无重叠时保持原名

    return mapping


def bipartite_align_merge(entries, model_a_idx=0, model_b_idx=1):
    """
    将 model_b 的 cluster label 对齐到 model_a 的空间，
    然后对每张图取两者的交集（都同意的 cluster）或 model_a 的值。
    """
    print(f"\n▶ 策略 H: Bipartite 对齐合并  "
          f"(A={entries[model_a_idx]['score']:.5f}, "
          f"B={entries[model_b_idx]['score']:.5f})")

    df_a = entries[model_a_idx]["df"]
    df_b = entries[model_b_idx]["df"]

    mapping = align_clusters_greedy(df_a, df_b)
    print(f"  对齐了 {len(mapping)} 个 cluster（共 {df_b['cluster'].nunique()} 个）")
    print(f"  非平凡对齐（b != a）: "
          f"{sum(1 for b,a in mapping.items() if b!=a)} 个")

    # 将 df_b 重标签
    df_b_aligned = df_b.copy()
    df_b_aligned["cluster"] = df_b_aligned["cluster"].map(mapping)

    # 合并：两模型同意 → 用该 cluster；不同 → 用 model_a
    merged = df_a.set_index("image_id")[["cluster"]].rename(
        columns={"cluster": "c_a"})
    merged["c_b"] = df_b_aligned.set_index("image_id")["cluster"]
    merged["cluster"] = merged.apply(
        lambda r: r["c_a"] if r["c_a"] == r["c_b"] else r["c_a"], axis=1
    )
    # 找出 b 中对齐后与 a 不同且 b 不是 singleton 的图，用 b 的意见
    b_sz = df_b_aligned["cluster"].value_counts()
    b_map = df_b_aligned.set_index("image_id")["cluster"].to_dict()
    for img_id in merged.index:
        ca = merged.loc[img_id, "c_a"]
        cb = b_map.get(img_id, ca)
        # 如果 a 认为是 singleton 但 b 认为是个大 cluster → 相信 b
        a_sz_val = df_a["cluster"].value_counts().get(ca, 0)
        b_sz_val = b_sz.get(cb, 0)
        if a_sz_val == 1 and b_sz_val >= 3:
            merged.loc[img_id, "cluster"] = cb

    df_out = merged[["cluster"]].reset_index()
    save(df_out, f"bipartite_align_A{model_a_idx}_B{model_b_idx}")
    return df_out


# ─────────────────────────────────────────────────────────────────
# 策略 I: Cluster 可信度排序 + 选择性替换
# 原理：对最优模型中的每个 cluster，计算"跨模型稳定性分"：
#       该 cluster 内的图片在其他模型中有多少比例被放到同一个 cluster。
#       稳定性低的 cluster（模型们对其内部成员意见分散）= 不可信，
#       对这些 cluster 的每张图单独重新分配（用其他模型的多数意见）。
# ─────────────────────────────────────────────────────────────────

def cluster_reliability_reassign(entries, low_reliability_threshold=0.3):
    """
    计算每个 cluster 的稳定性分，对低分 cluster 做图级重分配。
    稳定性分 = 该 cluster 内图片对在其他模型中仍在同一 cluster 的比例。
    """
    print(f"\n▶ 策略 I: Cluster 可信度重分配  "
          f"(threshold={low_reliability_threshold})")
    best_df   = entries[0]["df"].copy()
    best_sz   = best_df["cluster"].value_counts()
    best_c2i  = best_df.groupby("cluster")["image_id"].apply(set).to_dict()
    other     = entries[1:]
    other_maps = [e["df"].set_index("image_id")["cluster"].to_dict()
                  for e in other]

    # 计算每个 cluster 的稳定性分
    cluster_score = {}
    for cname, imgs in best_c2i.items():
        imgs = list(imgs)
        if len(imgs) < 2:
            cluster_score[cname] = 0.0   # singleton 天然不稳定
            continue
        agree = 0
        total = 0
        for i in range(len(imgs)):
            for j in range(i+1, len(imgs)):
                a, b = imgs[i], imgs[j]
                for om in other_maps:
                    ca, cb = om.get(a), om.get(b)
                    if ca and cb:
                        agree += int(ca == cb)
                        total += 1
        cluster_score[cname] = agree / total if total > 0 else 0.0

    # 统计
    scores = list(cluster_score.values())
    print(f"  cluster 稳定性分 均值={np.mean(scores):.3f} "
          f"中位={np.median(scores):.3f} "
          f"低分(<{low_reliability_threshold})数="
          f"{sum(1 for s in scores if s < low_reliability_threshold)}")

    # 对低稳定性 cluster 的每张图，用其他模型多数意见重分配
    low_clusters = {c for c, s in cluster_score.items()
                    if s < low_reliability_threshold}
    low_imgs = best_df[best_df["cluster"].isin(low_clusters)]["image_id"].tolist()
    print(f"  低可信度 cluster: {len(low_clusters)} 个, "
          f"涉及 {len(low_imgs)} 张图")

    reassigned = 0
    for img_id in low_imgs:
        votes = Counter()
        for om in other_maps:
            c = om.get(img_id)
            if c:
                votes[c] += 1
        if not votes:
            continue
        top_c, top_cnt = votes.most_common(1)[0]
        # 只有当多数意见明确（>30% 的其他模型同意）才替换
        if top_cnt / len(other) >= 0.3:
            idx = best_df[best_df["image_id"] == img_id].index
            best_df.loc[idx, "cluster"] = top_c
            reassigned += 1

    print(f"  重分配 {reassigned} 张图")
    save(best_df, f"reliability_th{int(low_reliability_threshold*100)}")
    return best_df, cluster_score


# ─────────────────────────────────────────────────────────────────
# 策略 J: 组合策略（Singleton 修复 + 大 Cluster 分裂 串联）
# ─────────────────────────────────────────────────────────────────

def combined_fix_split(entries, fix_ratio=0.4, split_conf=0.5,
                       min_size=20):
    """先分裂大 cluster，再修复 singleton，两步串联。"""
    print(f"\n▶ 策略 J: 组合（分裂→修复）")

    # 步骤 1: 分裂大 cluster（原位修改 entries[0] 的 df 副本）
    df_step1 = entries[0]["df"].copy()
    other     = entries[1:]
    n_other   = len(other)
    lookup    = [e["df"].set_index("image_id")["cluster"].to_dict()
                 for e in other]

    sz        = df_step1["cluster"].value_counts()
    big_names = sz[sz >= min_size].index.tolist()
    moved = 0
    for cname in big_names:
        imgs = df_step1[df_step1["cluster"] == cname]["image_id"].tolist()
        for img_id in imgs:
            votes = Counter()
            for lk in lookup:
                c = lk.get(img_id)
                if c and c != cname:
                    votes[c] += 1
            if votes:
                top_c, top_cnt = votes.most_common(1)[0]
                if top_cnt / n_other >= split_conf:
                    idx = df_step1[df_step1["image_id"] == img_id].index
                    df_step1.loc[idx, "cluster"] = top_c
                    moved += 1
    print(f"  步骤1 分裂: 移动 {moved} 张图")

    # 步骤 2: 修复 singleton
    sz2       = df_step1["cluster"].value_counts()
    sing_names = set(sz2[sz2 == 1].index)
    sing_imgs  = df_step1[df_step1["cluster"].isin(sing_names)]["image_id"].tolist()
    img2c      = df_step1.set_index("image_id")["cluster"].to_dict()

    fixed = 0
    for img_id in sing_imgs:
        votes = Counter()
        for e in other:
            row = e["df"][e["df"]["image_id"] == img_id]
            if row.empty:
                continue
            c = row.iloc[0]["cluster"]
            if e["df"]["cluster"].value_counts().get(c, 0) >= 2:
                votes[c] += 1
        if votes:
            top_c, top_cnt = votes.most_common(1)[0]
            if top_cnt / n_other >= fix_ratio:
                idx = df_step1[df_step1["image_id"] == img_id].index
                df_step1.loc[idx, "cluster"] = top_c
                fixed += 1
    print(f"  步骤2 修复 singleton: 修复 {fixed} 张图")

    save(df_step1, f"combined_split{int(split_conf*100)}_fix{int(fix_ratio*100)}")
    return df_step1


# ─────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("   Animal-CLEF 2026  进阶提分策略")
    print("=" * 60)

    entries = load_all(SUBMISSION_DIR)
    if len(entries) < 2:
        print("至少需要 2 个文件")
        return

    # D: 大 Cluster 分裂
    for conf in [0.4, 0.5, 0.6]:
        split_large_clusters(entries, min_cluster_size=20,
                             split_conf=conf)

    # E: Per-image 最优模型选择（稍慢，~1min）
    per_image_best_model(entries)

    # F: 贪心 Singleton 合并
    for sup in [2, 3, 4]:
        greedy_singleton_merge(entries, min_support=sup)

    # G: 权重随机搜索
    weight_search(entries, n_random=300, top_k_models=5)

    # H: Bipartite 对齐（top1 vs top2，top1 vs top3）
    bipartite_align_merge(entries, model_a_idx=0, model_b_idx=1)
    bipartite_align_merge(entries, model_a_idx=0, model_b_idx=2)

    # I: Cluster 可信度重分配
    for thr in [0.3, 0.5]:
        cluster_reliability_reassign(entries,
                                     low_reliability_threshold=thr)

    # J: 组合策略
    combined_fix_split(entries, fix_ratio=0.4, split_conf=0.5)
    combined_fix_split(entries, fix_ratio=0.3, split_conf=0.4)

    print("\n" + "=" * 60)
    print("✅ 全部完成，提交优先级建议：")
    print()
    print("  高价值（先提交这几个看方向）:")
    print("    submission_adv_split_large_c50.csv     ← 修 Precision")
    print("    submission_adv_greedy_merge_sup2.csv   ← 修 Recall")
    print("    submission_adv_combined_split50_fix40.csv ← 两者结合")
    print()
    print("  次优先（根据上面方向再调）:")
    print("    submission_adv_reliability_th30.csv")
    print("    submission_adv_weight_search_top5.csv")
    print("    submission_adv_per_image_best_model.csv")
    print()
    print("  LB 解读策略:")
    print("    若 split 系列涨 → precision 是瓶颈，加大 split_conf")
    print("    若 greedy_merge 涨 → recall 是瓶颈，降低 min_support")
    print("    两者都涨 → combined 是最终方向，继续调参数")
    print("=" * 60)


if __name__ == "__main__":
    main()
