import warnings
warnings.filterwarnings("ignore")
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader
import timm
from transformers import AutoModel
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import normalize
from wildlife_datasets.datasets import AnimalCLEF2026

# ============================================================
# 数据根目录：默认 = 本脚本所在目录（与 improved_solution.py 一致）
# 若数据在别处，可设置环境变量 ANIMAL_CLEF_ROOT 或改下面一行
# ============================================================
ROOT = os.environ.get('ANIMAL_CLEF_ROOT', os.path.dirname(os.path.abspath(__file__)))

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 32
NUM_WORKERS = 0  # Windows 下保持 0

# 每个子数据集的配置：模型类型、聚类距离阈值、图像尺寸、QueryExpansion 的 k
SPECIES_CONFIG = {
    'LynxID2025': {
        'model': 'miewid',
        'threshold': 0.35,   # 可调：越大→簇越少/越粗
        'image_size': 512,
        'qe_k': 5,
    },
    'SalamanderID2025': {
        'model': 'megadescriptor',
        'threshold': 0.25,
        'image_size': 384,
        'qe_k': 3,
    },
    'SeaTurtleID2022': {
        'model': 'megadescriptor',
        'threshold': 0.45,
        'image_size': 384,
        'qe_k': 8,
    },
    'TexasHornedLizards': {
        'model': 'miewid',
        'threshold': 0.30,
        'image_size': 512,
        'qe_k': 5,
    },
}

# ============================================================
# 模型加载
# ============================================================

class MiewIDWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(
            'conservationxlabs/miewid-msv3', trust_remote_code=True
        )

    def forward(self, x):
        return self.backbone(x)


class MegaDescriptorWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            'hf-hub:BVRA/MegaDescriptor-L-384', pretrained=True
        )
        self.backbone.reset_classifier(0)

    def forward(self, x):
        return self.backbone(x)


def get_model(model_type):
    if model_type == 'miewid':
        model = MiewIDWrapper()
    else:
        model = MegaDescriptorWrapper()
    model.to(DEVICE)
    model.eval()
    return model


# ============================================================
# 改进1：特征提取 + TTA（水平翻转）
#   原始图和翻转图的 embedding 相加后 L2 归一化
#   等价于对两种视角取平均，几乎无代价地提升表征质量
# ============================================================

def extract_features(model, dataset, image_size):
    dataset.transform = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, shuffle=False)
    all_features = []

    with torch.no_grad():
        for batch in loader:
            images = batch[0].to(DEVICE)

            # TTA：原图 + 水平翻转
            if DEVICE.type == 'cuda':
                with torch.cuda.amp.autocast():            # AMP 加速
                    feat = model(images) + model(torch.flip(images, dims=[3]))
            else:
                feat = model(images) + model(torch.flip(images, dims=[3]))

            # L2 归一化
            feat = torch.nn.functional.normalize(feat.float(), p=2, dim=1)
            all_features.append(feat.cpu().numpy())

    return np.concatenate(all_features)


# ============================================================
# 改进2：Query Expansion（k-NN 特征扩展）
#   每个样本的特征 = 自身 + alpha * k近邻平均
#   可以让同一个体的图片在嵌入空间里聚得更紧
# ============================================================

def query_expansion(features, k=5, alpha=0.5):
    sim_matrix = np.dot(features, features.T)                   # (N, N) 余弦相似度
    knn_indices = np.argsort(sim_matrix, axis=1)[:, -k:]        # 每行取 top-k（含自身）
    expanded = np.zeros_like(features)
    for i in range(features.shape[0]):
        expanded[i] = features[i] + alpha * np.mean(features[knn_indices[i]], axis=0)
    return normalize(expanded, axis=1, norm='l2')


# ============================================================
# 改进3：换用 AgglomerativeClustering（平均链接）
#   DBSCAN 的 min_samples=2 会把孤立个体标为 -1（噪声），
#   然后再给每个噪声点分配唯一 cluster，这在单张图个体上不稳定。
#   AgglomerativeClustering 不产生噪声点，所有样本都有确定归属。
# ============================================================

def cluster(features, image_ids, species, threshold):
    dist_matrix = np.clip(1.0 - np.dot(features, features.T), 0, 1)   # 余弦距离

    labels = AgglomerativeClustering(
        n_clusters=None,
        metric='precomputed',
        linkage='average',          # 平均链接：对大小不均的簇更鲁棒
        distance_threshold=threshold,
    ).fit_predict(dist_matrix)

    n_clusters = len(np.unique(labels))
    print(f'  [{species}] 聚类完成，发现 {n_clusters} 个个体')

    return pd.DataFrame({
        'image_id': image_ids,
        'cluster': [f'cluster_{species}_{lbl}' for lbl in labels],
    })


# ============================================================
# 主流程
# ============================================================

if __name__ == '__main__':
    print('加载数据集...')
    dataset_full = AnimalCLEF2026(
        ROOT,
        transform=None,
        load_label=True,
        factorize_label=True,
        check_files=False,
    )

    # 只处理 test 集，按子数据集分组
    test_meta = dataset_full.metadata[dataset_full.metadata['split'] == 'test']
    species_names = test_meta['dataset'].unique()
    print(f'共 {len(species_names)} 个子数据集: {list(species_names)}')

    results = []

    for species in species_names:
        print(f'\n正在处理 {species}...')
        cfg = SPECIES_CONFIG[species]

        # 子集
        sp_indices = test_meta[test_meta['dataset'] == species].index.values
        sp_dataset = dataset_full.get_subset(sp_indices)
        image_ids = test_meta.loc[sp_indices, 'image_id'].values
        print(f'  图片数：{len(sp_dataset)}')

        # 特征提取（含 TTA）
        model = get_model(cfg['model'])
        feats = extract_features(model, sp_dataset, cfg['image_size'])
        del model
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()

        # Query Expansion
        feats = query_expansion(feats, k=cfg['qe_k'])

        # 聚类
        result = cluster(feats, image_ids, species, cfg['threshold'])
        results.append(result)

    # 生成 submission.csv
    print('\n生成 submission.csv...')
    submission = pd.concat(results, ignore_index=True)
    submission.to_csv('submission.csv', index=False)
    print(f'完成！共 {len(submission)} 行。')
    print(submission.head())