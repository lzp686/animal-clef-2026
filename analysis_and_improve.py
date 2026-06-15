import os, glob, itertools
import pandas as pd
from collections import defaultdict

SUBMISSION_DIR = r"D:\lzp\code\kaggle\zip\zip\submission"
OUTPUT_DIR     = r"D:\lzp\code\kaggle\zip\zip\submission"

def load_original_models(submission_dir):
    paths = glob.glob(os.path.join(submission_dir, "*.csv"))
    entries = []
    for p in paths:
        name = os.path.basename(p)
        base = os.path.splitext(name)[0].split("_")[0]
        try:
            score = float(base)
        except:
            continue
        df = pd.read_csv(p)
        if "image_id" not in df.columns and "id" in df.columns:
            df = df.rename(columns={"id": "image_id"})
        entries.append({"score": score, "df": df, "name": name})

    entries.sort(key=lambda e: e["score"], reverse=True)
    print(f"加载 {len(entries)} 个原始模型：")
    for e in entries:
        print(f"  [{e['score']:.5f}]  {e['name']}")
    return entries

def build_cooccurrence_equal(entries):
    print(f"\n⏳ 构建 Co-occurrence 矩阵...")
    n = len(entries)
    co = defaultdict(int)
    for k, e in enumerate(entries):
        for _, grp in e["df"].groupby("cluster")["image_id"]:
            imgs = sorted(grp.tolist())
            for a, b in itertools.combinations(imgs, 2):
                co[(a, b)] += 1
        if (k+1) % 5 == 0 or k == n-1:
            print(f"  进度: {k+1}/{n}")
    print(f"  共 {len(co):,} 个有效配对")
    return co, n

def make_clustering(co, n_models, all_ids, threshold):
    parent = {x: x for x in all_ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    for (a, b), cnt in co.items():
        if cnt / n_models >= threshold:
            union(a, b)

    root2id, cid, rows = {}, 0, []
    for img in all_ids:
        r = find(img)
        if r not in root2id:
            root2id[r] = f"cluster_LynxID2025_{cid}"  # ← 修复这里
            cid += 1
        rows.append({"image_id": img, "cluster": root2id[r]})
    return pd.DataFrame(rows)

def save(df, tag):
    path = os.path.join(OUTPUT_DIR, f"submission_co5_{tag}.csv")
    out  = df[["image_id", "cluster"]].sort_values("image_id")
    out.to_csv(path, index=False)
    sz    = out["cluster"].value_counts()
    pairs = sum(s*(s-1)//2 for s in sz)
    print(f"  co5_{tag}  clusters={len(sz)}, pairs={pairs:,}")
    return pairs

def main():
    print("=" * 60)
    print("   Co-occurrence Round 5（cnt>=7 精准档位）")
    print("=" * 60)

    entries = load_original_models(SUBMISSION_DIR)
    n = len(entries)
    print(f"\n模型数量: {n}")
    print(f"cnt>=8 对应 threshold={8/n:.4f}  → co_50 (pairs=31,733) 0.35470")
    print(f"cnt>=7 对应 threshold={7/n:.4f}  → 本次目标")
    print(f"cnt>=6 对应 threshold={6/n:.4f}  → co_40 (pairs=46,027) 未知")

    all_ids = entries[0]["df"]["image_id"].tolist()
    co, _   = build_cooccurrence_equal(entries)

    print(f"\n生成 cnt>=7 档位：")
    thr = 7 / n
    df_out = make_clustering(co, n, all_ids, thr)
    pairs  = save(df_out, "cnt7")

    print(f"\n==============================")
    print(f"  cnt>=7  pairs = {pairs:,}")
    print(f"  vs co_50: {pairs - 31733:+,}")
    print(f"  vs co_60: {pairs - 29794:+,}")
    print(f"==============================")

    if pairs <= 40000:
        print("✅ pairs 合理，建议提交 submission_co5_cnt7.csv")
    elif pairs <= 46000:
        print("⚠️  pairs 偏多，酌情提交，有风险但仍值得一试")
    else:
        print("❌ pairs 过多，谨慎，Precision 可能崩溃")

if __name__ == "__main__":
    main()