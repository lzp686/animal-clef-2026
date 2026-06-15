import warnings
warnings.filterwarnings("ignore")
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import copy
import contextlib

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
import timm
from PIL import Image
import cv2
from transformers import AutoModel
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split

try:
    from hdbscan import HDBSCAN
    HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False

from wildlife_datasets.datasets import AnimalCLEF2026
from wildlife_tools.features import DeepFeatures
from wildlife_tools.similarity import CosineSimilarity


# ============================================================
# 路径和设备配置
# ============================================================
root = os.path.dirname(os.path.abspath(__file__))
_require_cuda = os.environ.get('REQUIRE_CUDA', '').strip().lower() in ('1', 'true', 'yes')
if _require_cuda and not torch.cuda.is_available():
    raise RuntimeError("已设置 REQUIRE_CUDA=1，但未检测到 CUDA。")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size = 16

local_mega_path = os.path.join(root, 'models', 'BVRA', 'MegaDescriptor-L-384')
local_miew_path = os.path.join(root, 'models', 'conservationxlabs', 'miewid-msv3')

# ============================================================
# ★ 新增：检索式识别配置（最核心的改动）
# ============================================================
# True: 有 train split 的子集，用 gallery 检索；无 train 的子集继续聚类
# False: 所有子集都用聚类（等同原始方案）
USE_RETRIEVAL_FOR_LABELED = True

# 检索时，test 样本与 gallery 最近邻相似度低于此阈值，则判定为"新个体"(unknown)
# 若高于此阈值，则认为该 test 图可认出身份
# 建议在 train 集上做留一法验证来校准；以下为各子集经验值
RETRIEVAL_THRESHOLD = {
    'LynxID2025':         0.60,
    'SalamanderID2025':   0.55,
    'SeaTurtleID2022':    0.58,
    'TexasHornedLizards': 0.55,
}
RETRIEVAL_THRESHOLD_DEFAULT = 0.57

# 检索时用 top-k 近邻投票（k=1 时直接取最近邻）
RETRIEVAL_TOP_K = 5

# ★ 新增：自动校准检索阈值
# True: 在有 train 的子集上做交叉验证，自动搜索最优阈值（更准但更慢）
AUTO_CALIBRATE_THRESHOLD = True
# 阈值搜索步长（越小越精确，越慢）
THRESHOLD_SEARCH_STEP = 0.02

# ★ 新增：unknown 个体聚类策略
# 对被判定为 unknown（低于检索阈值）的 test 图，单独做聚类把它们分组
# True: 对 unknown 图单独聚类（可能发现新个体群体）
# False: 每张 unknown 图各自成一个单独 identity
CLUSTER_UNKNOWNS = True

# ★ 新增：gallery 增强——将高置信度检索到的 test 样本加入 gallery
# 对被高置信检索到的 test 图，加入 gallery 再做第二轮检索（类似半监督）
USE_GALLERY_EXPANSION = False  # 实验性功能，谨慎开启
GALLERY_EXPANSION_THRESHOLD = 0.75  # 加入 gallery 的置信度门槛

# ============================================================
# 聚类参数（用于无 train 子集 或 unknown 样本的再聚类）
# ============================================================
eps_fallback = {
    'LynxID2025':         0.30,
    'SalamanderID2025':   0.20,
    'SeaTurtleID2022':    0.40,
    'TexasHornedLizards': 0.24,
}
agglo_threshold_fallback = {
    'LynxID2025':         0.35,
    'SalamanderID2025':   0.25,
    'SeaTurtleID2022':    0.45,
    'TexasHornedLizards': 0.30,
}

# ============================================================
# 实验开关
# ============================================================
FEATURE_STRATEGY = 'fusion'
RUN_SUBSETS_ONLY = None
ENABLE_FINETUNING = False
FINETUNE_DATASETS = ('LynxID2025',)
FINETUNE_TRAIN_RATIO = 0.8
FINETUNE_EPOCHS = 20
FINETUNE_BATCH_SIZE = 8
FINETUNE_ACCUMULATION_STEPS = 2
FINETUNE_LEARNING_RATE = 1e-4
FINETUNE_MARGIN = 0.2
FINETUNE_SAVE_DIR = os.path.join(root, 'finetuned_models')

USE_TTA = True
USE_MEGADETECTOR_CROP = True
USE_CLAHE_LIGHTING = False
USE_TEXTURE_SHARPEN = False
USE_LETTERBOX_TO_INPUT = False
YOLO_CROP_WEIGHT = 'md_v1000.0.0-redwood.pt'
YOLO_CROP_CONF = 0.35
YOLO_CROP_MARGIN = 0.05
YOLO_CROP_ENGINE = 'yolov5_hub'
YOLOV5_LOCAL_REPO = ''
YOLO_CROP_CLASSES = [14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
USE_SAM_REFINER = False
SAM_MODEL_WEIGHT = 'mobile_sam.pt'
SAM_BOX_EXPAND = 0.03
SAM_MASK_MIN_AREA_RATIO = 0.001

USE_LYNX_SPECIAL_PREPROCESS = True
LYNX_STAGE2_ENABLE = False
LYNX_STAGE3_ENABLE = False
LYNX_IR_SAT_MEAN_THRESHOLD = 22.0
LYNX_L_TARGET_MEAN = 128.0
LYNX_L_TARGET_STD = 64.0

USE_SALAMANDER_SPECIAL_PREPROCESS = True
SAL_GLARE_ENABLE = False
SAL_GLARE_L_THRESHOLD = 245
SAL_GLARE_MORPH_KERNEL = 3
SAL_GLARE_INPAINT_RADIUS = 3
SAL_GLARE_INPAINT_METHOD = 'telea'
SAL_ALIGN_ENABLE = False
SAL_L_RANGE_LOW = 40
SAL_L_RANGE_HIGH = 210
SAL_AB_REF_MEAN_A = 128.0
SAL_AB_REF_MEAN_B = 128.0
SAL_AB_STATS_PATH = ''
SAL_CLAHE_CLIP_NORMAL = 2.0
SAL_CLAHE_CLIP_GENTLE = 1.25
SAL_LOW_QUALITY_MEAN_L_LOW = 42.0
SAL_LOW_QUALITY_MEAN_L_HIGH = 205.0
SAL_LOW_QUALITY_STD_L_MAX = 28.0
SAL_TEXTURE_ENABLE = True
SAL_STAGE3_DENOISE = 'bilateral'
SAL_BILAT_D = 7
SAL_BILAT_SIGMA_COLOR = 52
SAL_BILAT_SIGMA_SPACE = 52
SAL_BILAT_D_GENTLE = 5
SAL_BILAT_SIGMA_COLOR_GENTLE = 38
SAL_BILAT_SIGMA_SPACE_GENTLE = 38
SAL_NLM_H = 6
SAL_NLM_H_GENTLE = 4
SAL_NLM_TEMPLATE = 7
SAL_NLM_SEARCH = 21
SAL_UNSHARP_SIGMA = 1.0
SAL_UNSHARP_AMOUNT = 0.14
SAL_UNSHARP_AMOUNT_GENTLE = 0.09
SAL_USE_EDGE_LETTERBOX = False

GRID_SEARCH_ON_TRAIN = True
AUTO_PICK_DBSCAN_OR_HDBSCAN = True
FORCED_CLUSTER_METHOD = 'agglomerative'
GRID_SEARCH_AGGLOMERATIVE = True
FIXED_DBSCAN_EPS = 0.3
FIXED_HDBSCAN_MIN_CLUSTER_SIZE = 2
FIXED_AGGLOMERATIVE_DISTANCE_THRESHOLD = 0.32
AGGLOMERATIVE_LINKAGE = 'average'

AGGLO_ENABLE_N_CLUSTERS_CAP = True
AGGLO_MAX_CLUSTERS_RATIO = 0.5
AGGLO_MIN_CLUSTERS = 5
AGGLO_MAX_CLUSTERS_PER_DATASET: dict = {
    'LynxID2025':         None,
    'SalamanderID2025':   None,
    'SeaTurtleID2022':    None,
    'TexasHornedLizards': None,
}

SALAMANDER_WEIGHT_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
                           1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8,
                           1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7,
                           2.8, 2.9, 3.0]
SEARCH_SALAMANDER_WEIGHT = True
SALAMANDER_MEGA_WEIGHT = 1.0
FUSION_WEIGHT_SEARCH_DATASETS = (
    'SalamanderID2025', 'SeaTurtleID2022', 'LynxID2025', 'TexasHornedLizards',
)
USE_SALAMANDER_PRIOR_FOR_NO_TRAIN_WEIGHT_SEARCH = True
NO_TRAIN_WEIGHT_SEARCH_DATASETS = ('TexasHornedLizards',)
SALAMANDER_PRIOR_METHOD = 'agglomerative'
SALAMANDER_PRIOR_PARAM = 0.25

_fusion_best_weights: dict = {}


# ============================================================
# 模型包装器
# ============================================================
class MiewIDWrapper(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.model = base_model

    def forward(self, x):
        if hasattr(self.model, 'get_embeddings'):
            return self.model.get_embeddings(x)
        try:
            out = self.model(x)
        except TypeError:
            out = self.model(pixel_values=x)
        if isinstance(out, torch.Tensor):
            if out.ndim == 3:
                return out.mean(dim=1)
            if out.ndim >= 2:
                return out
        if hasattr(out, 'pooler_output') and out.pooler_output is not None:
            return out.pooler_output
        if hasattr(out, 'last_hidden_state'):
            return out.last_hidden_state.mean(dim=1)
        if isinstance(out, (tuple, list)):
            for v in out:
                if isinstance(v, torch.Tensor) and v.ndim >= 2:
                    return v.mean(dim=1) if v.ndim == 3 else v
        if isinstance(out, dict) or hasattr(out, 'values'):
            for v in out.values():
                if isinstance(v, torch.Tensor) and v.ndim >= 2:
                    return v.mean(dim=1) if v.ndim == 3 else v
        raise RuntimeError("MiewIDWrapper: 无法从模型输出中提取嵌入向量")


def load_mega_model(local_path: str, device: str):
    for fname in ('model.safetensors', 'pytorch_model.bin'):
        weight_file = os.path.join(local_path, fname)
        if os.path.isfile(weight_file):
            try:
                model = timm.create_model(
                    'swin_large_patch4_window12_384',
                    pretrained=True,
                    pretrained_cfg_overlay=dict(file=weight_file),
                    num_classes=0,
                )
                return model.eval().to(device)
            except Exception:
                break
    model = timm.create_model('hf-hub:BVRA/MegaDescriptor-L-384', pretrained=True, num_classes=0)
    return model.eval().to(device)


@contextlib.contextmanager
def _offline_env():
    keys = ['HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE']
    old = {k: os.environ.get(k) for k in keys}
    for k in keys:
        os.environ[k] = '1'
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _hf_snapshot_ready(local_path: str) -> bool:
    return os.path.isdir(local_path) and os.path.isfile(os.path.join(local_path, 'config.json'))


def load_miew_model(local_path: str, device: str):
    if _hf_snapshot_ready(local_path):
        try:
            with _offline_env():
                base = AutoModel.from_pretrained(local_path, trust_remote_code=True, local_files_only=True)
            return MiewIDWrapper(base).eval().to(device)
        except Exception:
            pass
    base = AutoModel.from_pretrained('conservationxlabs/miewid-msv3', trust_remote_code=True)
    return MiewIDWrapper(base).eval().to(device)


# ============================================================
# ★★★ 核心新增：检索式识别器
# ============================================================
class GalleryRetriever:
    """
    基于 gallery（训练集）做 k-NN 检索，将 test 图匹配到已知 identity。
    - 相似度高于阈值 → 识别为已知 identity（top-k 投票）
    - 相似度低于阈值 → 标记为 unknown，交给后续聚类处理
    """

    def __init__(
        self,
        gallery_features: np.ndarray,
        gallery_labels: np.ndarray,
        threshold: float = 0.57,
        top_k: int = 5,
    ):
        self.gallery_features = gallery_features  # (N_gallery, D)，已 L2 归一化
        self.gallery_labels = np.array(gallery_labels)
        self.threshold = threshold
        self.top_k = top_k

    def retrieve(self, query_features: np.ndarray):
        """
        对 query_features (N_test, D) 做检索。
        返回:
          identities: list[str|None]  — None 表示 unknown
          max_sims:   np.ndarray       — 每个 query 的最高相似度
          top_k_sims: np.ndarray       — (N_test, k) top-k 相似度
        """
        # 余弦相似度矩阵 (N_test, N_gallery)
        sim_matrix = query_features @ self.gallery_features.T  # 均已 L2 归一化，直接点积即余弦

        # top-k 检索
        k = min(self.top_k, sim_matrix.shape[1])
        top_k_idx = np.argpartition(-sim_matrix, k - 1, axis=1)[:, :k]  # (N_test, k)
        top_k_sims = np.take_along_axis(sim_matrix, top_k_idx, axis=1)   # (N_test, k)
        top_k_labels = self.gallery_labels[top_k_idx]                     # (N_test, k)

        # 按相似度加权投票
        identities = []
        max_sims = top_k_sims.max(axis=1)

        for i in range(len(query_features)):
            if max_sims[i] < self.threshold:
                identities.append(None)  # unknown
                continue
            # 加权投票：相似度作为权重
            label_weights: dict = {}
            for sim, lbl in zip(top_k_sims[i], top_k_labels[i]):
                if sim >= self.threshold:
                    label_weights[lbl] = label_weights.get(lbl, 0.0) + float(sim)
            if not label_weights:
                identities.append(None)
            else:
                identities.append(max(label_weights, key=label_weights.get))

        return identities, max_sims, top_k_sims


def calibrate_threshold(
    gallery_features: np.ndarray,
    gallery_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    dataset_name: str,
    top_k: int = 5,
) -> float:
    """
    在 validation 集上搜索最优检索阈值。
    评估指标：Macro F1（同时考虑识别准确率和 unknown 判定）
    val_labels 里没有在 gallery 中出现的个体视为 unknown（label=-1 处理）
    """
    # 判断 val 中哪些 identity 存在于 gallery（in-gallery），哪些不存在（out-of-gallery）
    gallery_id_set = set(gallery_labels)
    is_in_gallery = np.array([lbl in gallery_id_set for lbl in val_labels])

    # 计算 val 对 gallery 的相似度矩阵
    sim_matrix = val_features @ gallery_features.T  # (N_val, N_gallery)
    k = min(top_k, sim_matrix.shape[1])
    top_k_idx = np.argpartition(-sim_matrix, k - 1, axis=1)[:, :k]
    top_k_sims = np.take_along_axis(sim_matrix, top_k_idx, axis=1)
    top_k_labs = gallery_labels[top_k_idx]

    best_thr, best_f1 = 0.5, -1.0
    thr_range = np.arange(0.30, 0.90, THRESHOLD_SEARCH_STEP)

    for thr in thr_range:
        correct = 0
        total = len(val_features)

        for i in range(total):
            max_sim = top_k_sims[i].max()
            pred_unknown = max_sim < thr

            if is_in_gallery[i]:
                # 应被识别：如果 unknown 则错；如果预测为已知则检查 label 是否正确
                if pred_unknown:
                    pass  # wrong
                else:
                    # 加权投票取 label
                    lw: dict = {}
                    for sim, lbl in zip(top_k_sims[i], top_k_labs[i]):
                        if sim >= thr:
                            lw[lbl] = lw.get(lbl, 0.0) + float(sim)
                    pred_lbl = max(lw, key=lw.get) if lw else None
                    if pred_lbl == val_labels[i]:
                        correct += 1
            else:
                # 应为 unknown
                if pred_unknown:
                    correct += 1  # 正确识别为 unknown

        f1 = correct / total
        if f1 > best_f1:
            best_f1, best_thr = f1, thr

    print(f"  [{dataset_name}] 校准最优阈值={best_thr:.3f}，准确率={best_f1:.4f}")
    return float(best_thr)


def retrieval_predict(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    dataset_name: str,
    threshold: float,
    top_k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    对 test_features 做 gallery 检索。
    返回:
      final_labels: np.ndarray of str  — 已知 identity 用原始 label，unknown 用临时负数占位
      unknown_mask: np.ndarray of bool  — True 表示 unknown，需要后续聚类
    """
    retriever = GalleryRetriever(train_features, train_labels, threshold, top_k)
    identities, max_sims, _ = retriever.retrieve(test_features)

    final_labels = []
    unknown_mask = []
    for ident in identities:
        if ident is None:
            final_labels.append('__unknown__')
            unknown_mask.append(True)
        else:
            final_labels.append(str(ident))
            unknown_mask.append(False)

    print(
        f"  [{dataset_name}] 检索结果: {sum(not u for u in unknown_mask)} 已识别 / "
        f"{sum(unknown_mask)} unknown (阈值={threshold:.3f})"
    )
    return np.array(final_labels), np.array(unknown_mask)


def cluster_unknown_samples(
    unknown_features: np.ndarray,
    dataset_name: str,
    known_id_count: int,
    best_params: dict,
) -> np.ndarray:
    """
    对 unknown 样本单独聚类，返回新的 cluster 标签（从 known_id_count 开始编号）。
    """
    if len(unknown_features) == 0:
        return np.array([], dtype=int)
    if len(unknown_features) == 1:
        return np.array([known_id_count])

    sim = compute_similarity(unknown_features)
    p = best_params

    if p['method'] == 'agglomerative':
        labels = run_Agglomerative(sim, p['param'], dataset_name=dataset_name)
    elif p['method'] == 'hdbscan' and HAS_HDBSCAN:
        labels = run_HDBSCAN(sim, min_cluster_size=p['param'])
    else:
        labels = run_DBSCAN(sim, eps=p['param'])

    # 重新编号，从 known_id_count 开始，避免与已知 identity 的数字 ID 冲突
    unique_labels = np.unique(labels)
    remap = {old: (i + known_id_count) for i, old in enumerate(unique_labels)}
    return np.array([remap[l] for l in labels])


# ============================================================
# 图像预处理管线（保持与 v2 一致）
# ============================================================
def smart_crop_and_pad(image, bbox, target_size=256, pad_ratio=0.15):
    x1, y1, x2, y2 = bbox
    h, w = image.shape[:2]
    pad_x = int((x2 - x1) * pad_ratio)
    pad_y = int((y2 - y1) * pad_ratio)
    x1 = max(0, x1 - pad_x); y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x); y2 = min(h, y2 + pad_y)
    crop = image[y1:y2, x1:x2]
    crop_h, crop_w = crop.shape[:2]
    scale = target_size / max(crop_h, crop_w)
    new_h = int(crop_h * scale); new_w = int(crop_w * scale)
    resized = cv2.resize(crop, (new_w, new_h))
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    y_off = (target_size - new_h) // 2; x_off = (target_size - new_w) // 2
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
    return canvas


def relabel_negatives(labels: np.ndarray) -> np.ndarray:
    labels = np.array(labels, dtype=int)
    neg_idx = np.where(labels == -1)[0]
    if len(neg_idx) == 0:
        return labels
    start = labels.max() + 1
    labels[neg_idx] = np.arange(start, start + len(neg_idx))
    return labels


def _distance_matrix(similarity: np.ndarray) -> np.ndarray:
    dist = np.clip(1.0 - np.asarray(similarity, dtype=np.float64), 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    return dist


def run_DBSCAN(similarity: np.ndarray, eps: float) -> np.ndarray:
    dist = _distance_matrix(similarity)
    labels = DBSCAN(eps=eps, metric='precomputed', min_samples=2).fit_predict(dist)
    return relabel_negatives(labels)


def run_HDBSCAN(similarity: np.ndarray, min_cluster_size: int = 2) -> np.ndarray:
    if not HAS_HDBSCAN:
        raise RuntimeError("hdbscan 未安装")
    dist = _distance_matrix(similarity)
    labels = HDBSCAN(min_cluster_size=min_cluster_size, metric='precomputed').fit_predict(dist)
    return relabel_negatives(labels)


def _get_agglo_max_clusters(n_samples: int, dataset_name=None):
    if not AGGLO_ENABLE_N_CLUSTERS_CAP:
        return None
    if dataset_name is not None:
        per = AGGLO_MAX_CLUSTERS_PER_DATASET.get(dataset_name)
        if per is not None:
            return max(AGGLO_MIN_CLUSTERS, int(per))
    return max(AGGLO_MIN_CLUSTERS, int(n_samples * AGGLO_MAX_CLUSTERS_RATIO))


def run_Agglomerative(similarity: np.ndarray, distance_threshold: float, dataset_name=None) -> np.ndarray:
    dist = _distance_matrix(similarity)
    n = dist.shape[0]
    clf = AgglomerativeClustering(
        n_clusters=None, distance_threshold=float(distance_threshold),
        metric='precomputed', linkage=AGGLOMERATIVE_LINKAGE,
    )
    labels = np.asarray(clf.fit_predict(dist), dtype=int)
    max_k = _get_agglo_max_clusters(n, dataset_name)
    if max_k is not None:
        n_found = int(np.unique(labels).shape[0])
        if n_found > max_k:
            k_use = max(2, min(max_k, n - 1))
            clf2 = AgglomerativeClustering(n_clusters=k_use, metric='precomputed', linkage=AGGLOMERATIVE_LINKAGE)
            labels = np.asarray(clf2.fit_predict(dist), dtype=int)
    return labels


# ============================================================
# YOLO 裁剪（完整保留 v2 逻辑）
# ============================================================
_yolo_crop_model = None
_yolov5_hub_crop_model = None
_crop_engine_resolved = None
_sam_refiner_model = None
_warned_ultralytics_numpy_missing = False


def _yolo_crop_weight_path() -> str:
    w = str(YOLO_CROP_WEIGHT).strip()
    if os.path.isfile(w):
        return w
    p = os.path.join(root, w)
    if os.path.isfile(p):
        return p
    return w


def _resolved_crop_engine() -> str:
    e = (YOLO_CROP_ENGINE or 'auto').strip().lower()
    if e == 'ultralytics':
        return 'ultralytics'
    if e == 'yolov5_hub':
        return 'yolov5_hub'
    w = _yolo_crop_weight_path()
    bn = os.path.basename(str(w)).lower()
    if 'md_v' in bn or 'megadetector' in bn or 'mdv' in bn:
        return 'yolov5_hub'
    return 'ultralytics'


def _crop_engine() -> str:
    global _crop_engine_resolved
    if _crop_engine_resolved is None:
        _crop_engine_resolved = _resolved_crop_engine()
    return _crop_engine_resolved


def _yolov5_repo_candidates():
    out = []
    lr = str(YOLOV5_LOCAL_REPO).strip() if YOLOV5_LOCAL_REPO else ''
    if lr:
        out.append(lr)
    env = os.environ.get('YOLOV5_REPO', '').strip()
    if env:
        out.append(env)
    out.append(os.path.join(root, 'yolov5'))
    seen, uniq = set(), []
    for p in out:
        ap = os.path.abspath(p)
        if ap not in seen:
            seen.add(ap)
            uniq.append(p)
    return uniq


def _resolve_yolov5_repo_dir():
    for p in _yolov5_repo_candidates():
        if p and os.path.isfile(os.path.join(p, 'hubconf.py')):
            return p
    return None


def _load_yolov5_hub_custom(wpath: str):
    dev = 'cpu' if device == 'cpu' else 'cuda:0'
    local_repo = _resolve_yolov5_repo_dir()
    if local_repo is not None:
        m = torch.hub.load(local_repo, 'custom', path=wpath, device=dev, source='local', trust_repo=True)
    else:
        try:
            m = torch.hub.load('ultralytics/yolov5', 'custom', path=wpath, device=dev, trust_repo=True)
        except RuntimeError as e:
            raise RuntimeError(f'YOLOv5 裁剪需本地 yolov5 仓库。原始错误: {e}') from e
    m.conf = YOLO_CROP_CONF
    m.eval()
    return m


def _yolov5_xyxy_from_result(det_out):
    try:
        if hasattr(det_out, 'xyxy'):
            t = det_out.xyxy[0]
        elif isinstance(det_out, (list, tuple)):
            t = det_out[0]
        else:
            t = det_out
    except (IndexError, AttributeError, TypeError):
        return np.zeros((0, 6), dtype=np.float32)
    if t is None or (hasattr(t, 'numel') and t.numel() == 0):
        return np.zeros((0, 6), dtype=np.float32)
    arr = t.detach().cpu().numpy() if hasattr(t, 'cpu') else np.asarray(t, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 6), dtype=np.float32)
    return arr


def _yolov5_class_ids_for_weight(wpath: str):
    bn = os.path.basename(str(wpath)).lower()
    if 'md_v' in bn or 'megadetector' in bn or 'mdv' in bn:
        return [0]
    if YOLO_CROP_CLASSES is not None and len(YOLO_CROP_CLASSES) > 0:
        return list(YOLO_CROP_CLASSES)
    return None


def _get_ultralytics_crop_model():
    global _yolo_crop_model
    if _yolo_crop_model is None:
        from ultralytics import YOLO
        _yolo_crop_model = YOLO(_yolo_crop_weight_path())
    return _yolo_crop_model


def _get_yolov5_hub_crop_model():
    global _yolov5_hub_crop_model
    if _yolov5_hub_crop_model is None:
        wpath = _yolo_crop_weight_path()
        if not os.path.isfile(wpath):
            raise FileNotFoundError(f'YOLOv5 裁剪权重未找到: {wpath}')
        _yolov5_hub_crop_model = _load_yolov5_hub_custom(wpath)
    return _yolov5_hub_crop_model


def _pil_rgb_uint8_hwc(pil_img: Image.Image) -> np.ndarray:
    arr = np.asarray(pil_img.convert('RGB'), dtype=np.uint8)
    return np.ascontiguousarray(arr)


def _clamp_xyxy(x1, y1, x2, y2, w, h):
    x1i = max(0, min(int(x1), w - 1)); y1i = max(0, min(int(y1), h - 1))
    x2i = max(1, min(int(x2), w));     y2i = max(1, min(int(y2), h))
    if x2i <= x1i: x2i = min(w, x1i + 1)
    if y2i <= y1i: y2i = min(h, y1i + 1)
    return x1i, y1i, x2i, y2i


def _expand_box_ratio(x1, y1, x2, y2, w, h, ratio):
    bw = max(1.0, float(x2 - x1)); bh = max(1.0, float(y2 - y1))
    dx = bw * float(ratio); dy = bh * float(ratio)
    return _clamp_xyxy(x1 - dx, y1 - dy, x2 + dx, y2 + dy, w, h)


def _yolo_crop(pil_img: Image.Image) -> Image.Image:
    w, h = pil_img.size
    margin = YOLO_CROP_MARGIN
    eng = _crop_engine()
    wpath = _yolo_crop_weight_path()
    rgb_pil = pil_img.convert('RGB')

    if eng == 'yolov5_hub':
        det = _get_yolov5_hub_crop_model()
        bn = os.path.basename(str(wpath)).lower()
        if 'md_v' in bn or 'megadetector' in bn or 'mdv' in bn:
            inp = _pil_rgb_uint8_hwc(rgb_pil)
        else:
            inp = cv2.cvtColor(_pil_rgb_uint8_hwc(rgb_pil), cv2.COLOR_RGB2BGR)
        cls_ids = _yolov5_class_ids_for_weight(wpath)
        with torch.no_grad():
            raw = det(inp)
        d = _yolov5_xyxy_from_result(raw)
        if d.shape[0] == 0:
            return pil_img
        if cls_ids is not None:
            mask = np.isin(d[:, 5].astype(np.int64), cls_ids)
            if not mask.any():
                return pil_img
            d = d[mask]
        best_i = int(np.argmax(d[:, 4]))
        x1, y1, x2, y2 = map(float, d[best_i, :4])
    else:
        global _warned_ultralytics_numpy_missing
        det = _get_ultralytics_crop_model()
        dev = 0 if device == 'cuda' else 'cpu'
        kw = dict(source=rgb_pil, conf=YOLO_CROP_CONF, verbose=False, device=dev)
        if YOLO_CROP_CLASSES:
            kw['classes'] = list(YOLO_CROP_CLASSES)
        try:
            res = det.predict(**kw)[0]
        except RuntimeError as e:
            if 'Numpy is not available' in str(e):
                if not _warned_ultralytics_numpy_missing:
                    print("    [YOLO crop][警告] numpy 不可用，跳过裁剪。")
                    _warned_ultralytics_numpy_missing = True
                return pil_img
            raise
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return pil_img
        try:
            confs = boxes.conf.cpu().numpy()
            xyxy = boxes.xyxy.cpu().numpy()
        except RuntimeError:
            return pil_img
        best_i = int(np.argmax(confs))
        x1, y1, x2, y2 = map(float, xyxy[best_i])

    x1i, y1i, x2i, y2i = _expand_box_ratio(x1, y1, x2, y2, w, h, margin)
    if x2i <= x1i or y2i <= y1i:
        return pil_img
    return pil_img.crop((x1i, y1i, x2i, y2i))


def _clahe_lighting(pil_img: Image.Image) -> Image.Image:
    img_np = cv2.cvtColor(np.asarray(pil_img.convert('RGB')), cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(img_np)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    merged = cv2.merge((l_ch, a_ch, b_ch))
    return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))


def _texture_sharpen(pil_img: Image.Image) -> Image.Image:
    img_np = np.asarray(pil_img.convert('RGB')).astype(np.float32)
    blurred = cv2.GaussianBlur(img_np, (0, 0), 1.2)
    sharp = cv2.addWeighted(img_np, 1.1, blurred, -0.1, 0.0)
    return Image.fromarray(np.clip(sharp, 0, 255).astype(np.uint8))


def _lynx_is_ir_like(rgb_u8: np.ndarray) -> bool:
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
    return float(hsv[:, :, 1].mean()) < float(LYNX_IR_SAT_MEAN_THRESHOLD)


def _lynx_stage2_align(rgb_pil: Image.Image) -> Image.Image:
    rgb = np.asarray(rgb_pil.convert('RGB'), dtype=np.uint8)
    ir_like = _lynx_is_ir_like(rgb)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    if ir_like:
        a_ch[:, :] = 128.0; b_ch[:, :] = 128.0
    else:
        a_ch = 128.0 + 0.8 * (a_ch - 128.0)
        b_ch = 128.0 + 0.8 * (b_ch - 128.0)
    over = (l_ch > 240.0).astype(np.uint8) * 255
    if over.any():
        l_u8 = np.clip(l_ch, 0, 255).astype(np.uint8)
        l_ch = cv2.inpaint(l_u8, over, inpaintRadius=3, flags=cv2.INPAINT_TELEA).astype(np.float32)
    mu = float(l_ch.mean()); sd = float(l_ch.std())
    if sd > 1e-6:
        l_ch = (l_ch - mu) / sd * LYNX_L_TARGET_STD + LYNX_L_TARGET_MEAN
    l_ch = np.clip(l_ch, 0, 255)
    lab_out = np.stack([l_ch, a_ch, b_ch], axis=2).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB))


def _lynx_stage3_texture(rgb_pil: Image.Image) -> Image.Image:
    rgb = np.asarray(rgb_pil.convert('RGB'), dtype=np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    l_den = cv2.fastNlMeansDenoising(l_ch, h=4)
    blurred = cv2.GaussianBlur(l_den.astype(np.float32), (0, 0), 1.0)
    l_sharp = np.clip(l_den.astype(np.float32) + 0.15 * (l_den.astype(np.float32) - blurred), 0, 255).astype(np.uint8)
    merged = cv2.merge((l_sharp, a_ch, b_ch))
    return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))


def _sal_low_quality_check(l_ch: np.ndarray) -> bool:
    mu = float(l_ch.mean()); sd = float(l_ch.std())
    return mu < SAL_LOW_QUALITY_MEAN_L_LOW or mu > SAL_LOW_QUALITY_MEAN_L_HIGH or sd < SAL_LOW_QUALITY_STD_L_MAX


def _sal_preprocess(rgb_pil: Image.Image) -> Image.Image:
    rgb = np.asarray(rgb_pil.convert('RGB'), dtype=np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab.astype(np.float32))
    low_q = _sal_low_quality_check(l_ch)

    if SAL_GLARE_ENABLE:
        l_u8 = np.clip(l_ch, 0, 255).astype(np.uint8)
        glare_mask = (l_u8 > SAL_GLARE_L_THRESHOLD).astype(np.uint8) * 255
        if glare_mask.any():
            k = SAL_GLARE_MORPH_KERNEL
            glare_mask = cv2.dilate(glare_mask, np.ones((k, k), np.uint8))
            flag = cv2.INPAINT_TELEA if SAL_GLARE_INPAINT_METHOD == 'telea' else cv2.INPAINT_NS
            l_u8 = cv2.inpaint(l_u8, glare_mask, SAL_GLARE_INPAINT_RADIUS, flag)
            l_ch = l_u8.astype(np.float32)

    if SAL_ALIGN_ENABLE:
        l_min, l_max = l_ch.min(), l_ch.max()
        if l_max > l_min:
            l_ch = (l_ch - l_min) / (l_max - l_min) * (SAL_L_RANGE_HIGH - SAL_L_RANGE_LOW) + SAL_L_RANGE_LOW
        if SAL_AB_STATS_PATH and os.path.isfile(SAL_AB_STATS_PATH):
            stats = np.load(SAL_AB_STATS_PATH)
            ref_a, ref_b = float(stats['mean_a']), float(stats['mean_b'])
        else:
            ref_a, ref_b = SAL_AB_REF_MEAN_A, SAL_AB_REF_MEAN_B
        a_ch = a_ch + (ref_a - float(a_ch.mean()))
        b_ch = b_ch + (ref_b - float(b_ch.mean()))
        clip_limit = SAL_CLAHE_CLIP_GENTLE if low_q else SAL_CLAHE_CLIP_NORMAL
        l_u8 = np.clip(l_ch, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_u8).astype(np.float32)

    if SAL_TEXTURE_ENABLE:
        l_u8 = np.clip(l_ch, 0, 255).astype(np.uint8)
        if SAL_STAGE3_DENOISE == 'bilateral':
            d = SAL_BILAT_D_GENTLE if low_q else SAL_BILAT_D
            sc = SAL_BILAT_SIGMA_COLOR_GENTLE if low_q else SAL_BILAT_SIGMA_COLOR
            ss = SAL_BILAT_SIGMA_SPACE_GENTLE if low_q else SAL_BILAT_SIGMA_SPACE
            l_den = cv2.bilateralFilter(l_u8, d, sc, ss)
        else:
            h = SAL_NLM_H_GENTLE if low_q else SAL_NLM_H
            l_den = cv2.fastNlMeansDenoising(l_u8, h=h, templateWindowSize=SAL_NLM_TEMPLATE, searchWindowSize=SAL_NLM_SEARCH)
        amt = SAL_UNSHARP_AMOUNT_GENTLE if low_q else SAL_UNSHARP_AMOUNT
        blurred = cv2.GaussianBlur(l_den.astype(np.float32), (0, 0), SAL_UNSHARP_SIGMA)
        l_ch = np.clip(l_den.astype(np.float32) + amt * (l_den.astype(np.float32) - blurred), 0, 255)

    a_ch = np.clip(a_ch, 0, 255); b_ch = np.clip(b_ch, 0, 255)
    merged = cv2.merge([np.clip(l_ch, 0, 255).astype(np.uint8), a_ch.astype(np.uint8), b_ch.astype(np.uint8)])
    return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))


def animal_preprocess_pipeline(pil_img: Image.Image, dataset_name=None) -> Image.Image:
    img = pil_img.convert('RGB')
    if USE_MEGADETECTOR_CROP:
        try:
            img = _yolo_crop(img)
        except Exception:
            pass
    if USE_LYNX_SPECIAL_PREPROCESS and dataset_name == 'LynxID2025':
        if LYNX_STAGE2_ENABLE:
            img = _lynx_stage2_align(img)
        if LYNX_STAGE3_ENABLE:
            img = _lynx_stage3_texture(img)
    if USE_SALAMANDER_SPECIAL_PREPROCESS and dataset_name == 'SalamanderID2025':
        img = _sal_preprocess(img)
    if USE_CLAHE_LIGHTING:
        img = _clahe_lighting(img)
    if USE_TEXTURE_SHARPEN:
        img = _texture_sharpen(img)
    return img


def resize_letterbox_square(img: Image.Image, target_size: int, pad_mode: str = 'gray') -> Image.Image:
    img = img.convert('RGB')
    w, h = img.size
    scale = target_size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.BICUBIC)
    left = (target_size - new_w) // 2; top = (target_size - new_h) // 2
    right = target_size - new_w - left; bottom = target_size - new_h - top
    if pad_mode == 'edge':
        arr = np.asarray(img, dtype=np.uint8)
        arr = cv2.copyMakeBorder(arr, top, bottom, left, right, borderType=cv2.BORDER_REPLICATE)
        return Image.fromarray(arr)
    canvas = Image.new('RGB', (target_size, target_size), (128, 128, 128))
    canvas.paste(img, (left, top))
    return canvas


def _build_geom_transform(target_size: int, dataset_name=None):
    if USE_LETTERBOX_TO_INPUT:
        use_edge = (
            (USE_LYNX_SPECIAL_PREPROCESS and dataset_name == 'LynxID2025')
            or (USE_SALAMANDER_SPECIAL_PREPROCESS and dataset_name == 'SalamanderID2025' and SAL_USE_EDGE_LETTERBOX)
        )
        pad_mode = 'edge' if use_edge else 'gray'
        return T.Lambda(lambda im: resize_letterbox_square(im, target_size, pad_mode=pad_mode))
    return T.Resize((target_size, target_size), interpolation=T.InterpolationMode.BICUBIC)


def _maybe_preprocess_lambda(dataset_name=None):
    if (USE_MEGADETECTOR_CROP or USE_CLAHE_LIGHTING or USE_TEXTURE_SHARPEN
            or USE_LYNX_SPECIAL_PREPROCESS or USE_SALAMANDER_SPECIAL_PREPROCESS):
        return T.Lambda(lambda im: animal_preprocess_pipeline(im, dataset_name=dataset_name))
    return T.Lambda(lambda im: im.convert('RGB'))


# ============================================================
# 特征提取
# ============================================================
TTA_VIEWS_CONFIG = {
    'SalamanderID2025': [
        [],
        [T.RandomHorizontalFlip(p=1.0)],
        [T.RandomVerticalFlip(p=1.0)],
        [T.functional.rotate, 90],
        [T.ColorJitter(brightness=0.15, contrast=0.15)],
    ],
    'SeaTurtleID2022': [
        [],
        [T.RandomHorizontalFlip(p=1.0)],
        [T.ColorJitter(brightness=0.2, contrast=0.1)],
    ],
    'LynxID2025': [[], [T.RandomHorizontalFlip(p=1.0)]],
    'TexasHornedLizards': [[], [T.RandomHorizontalFlip(p=1.0)]],
}
TTA_VIEWS_CONFIG['__default__'] = [[], [T.RandomHorizontalFlip(p=1.0)]]


def _build_tta_transform(base_pre, geom, augments: list, normalize) -> T.Compose:
    processed = []
    i = 0
    while i < len(augments):
        if augments[i] is T.functional.rotate:
            angle = augments[i + 1]
            processed.append(T.Lambda(lambda im, a=angle: T.functional.rotate(im, a)))
            i += 2
        else:
            processed.append(augments[i]); i += 1
    return T.Compose([base_pre, geom] + processed + [T.ToTensor(), normalize])


def _extract_once(model, dataset_copy, transform, device, batch_size):
    dataset_copy.set_transform(transform)
    extractor = DeepFeatures(model=model, device=device, batch_size=batch_size, num_workers=0)
    feats = np.array(extractor(dataset_copy))
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return feats / norms


def extract_features_single(model, dataset, size: int, tta: bool = True, dataset_name=None) -> np.ndarray:
    pre = _maybe_preprocess_lambda(dataset_name=dataset_name)
    geom = _build_geom_transform(size, dataset_name=dataset_name)
    normalize = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    base_tf = T.Compose([pre, geom, T.ToTensor(), normalize])
    flip_tf = T.Compose([pre, geom, T.RandomHorizontalFlip(p=1.0), T.ToTensor(), normalize])
    ds = copy.copy(dataset)
    feats = _extract_once(model, ds, base_tf, device, batch_size)
    if tta:
        ds_flip = copy.copy(dataset)
        feats_flip = _extract_once(model, ds_flip, flip_tf, device, batch_size)
        feats = (feats + feats_flip) / 2.0
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        feats = feats / norms
    return feats


def extract_features_tta_multiview(model, dataset, size: int, dataset_name=None) -> np.ndarray:
    pre = _maybe_preprocess_lambda(dataset_name=dataset_name)
    geom = _build_geom_transform(size, dataset_name=dataset_name)
    normalize = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    views_cfg = TTA_VIEWS_CONFIG.get(dataset_name, TTA_VIEWS_CONFIG['__default__'])
    all_feats = []
    for idx, augments in enumerate(views_cfg):
        tf = _build_tta_transform(pre, geom, augments, normalize)
        ds_copy = copy.copy(dataset)
        feats = _extract_once(model, ds_copy, tf, device, batch_size)
        all_feats.append(feats)
        print(f"    视图 {idx+1}/{len(views_cfg)} 完成，shape={feats.shape}")
    stacked = np.stack(all_feats, axis=0)
    mean_feats = stacked.mean(axis=0)
    norms = np.linalg.norm(mean_feats, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mean_feats / norms


def fuse_with_weight(feat_mega: np.ndarray, feat_miew: np.ndarray, w_mega: float) -> np.ndarray:
    w_miew = 3.0 - w_mega
    fused = np.concatenate([feat_mega * w_mega, feat_miew * w_miew], axis=1)
    norms = np.linalg.norm(fused, axis=1, keepdims=True)
    return fused / np.where(norms == 0, 1.0, norms)


def compute_similarity(features: np.ndarray) -> np.ndarray:
    matcher = CosineSimilarity()
    sim = matcher(features, features)
    if isinstance(sim, dict):
        sim = next(iter(sim.values()))
    return np.array(sim, dtype=np.float64)


def search_best_agglo_threshold(similarity, true_labels, threshold_grid=None, dataset_name=None):
    if threshold_grid is None:
        threshold_grid = np.arange(0.06, 0.55, 0.02)
    best_t, best_ari = 0.35, -1.0
    for t in threshold_grid:
        pred = run_Agglomerative(similarity, t, dataset_name=dataset_name)
        ari = adjusted_rand_score(true_labels, pred)
        if ari > best_ari:
            best_ari, best_t = ari, t
    return best_t, best_ari


def search_best_dbscan_eps(similarity, true_labels, eps_grid=None):
    if eps_grid is None:
        eps_grid = np.arange(0.10, 0.55, 0.02)
    best_eps, best_ari = 0.3, -1.0
    for eps in eps_grid:
        pred = run_DBSCAN(similarity, eps)
        ari = adjusted_rand_score(true_labels, pred)
        if ari > best_ari:
            best_ari, best_eps = ari, eps
    return best_eps, best_ari


def search_best_hdbscan_mcs(similarity, true_labels, mcs_grid=None):
    if not HAS_HDBSCAN:
        return 2, -1.0
    if mcs_grid is None:
        mcs_grid = [2, 3, 4, 5, 6, 8]
    best_mcs, best_ari = 2, -1.0
    for mcs in mcs_grid:
        pred = run_HDBSCAN(similarity, min_cluster_size=mcs)
        ari = adjusted_rand_score(true_labels, pred)
        if ari > best_ari:
            best_ari, best_mcs = ari, mcs
    return best_mcs, best_ari


def search_fusion_weight(feat_mega_train, feat_miew_train, true_labels, threshold_grid=None, dataset_name='dataset'):
    if threshold_grid is None:
        threshold_grid = np.arange(0.06, 0.55, 0.01)
    best_w, best_thr, best_ari = 1.0, 0.35, -1.0
    for w in SALAMANDER_WEIGHT_GRID:
        fused = fuse_with_weight(feat_mega_train, feat_miew_train, w)
        sim = compute_similarity(fused)
        thr, ari = search_best_agglo_threshold(sim, true_labels, threshold_grid, dataset_name=dataset_name)
        if ari > best_ari:
            best_ari, best_w, best_thr = ari, w, thr
    print(f"  => {dataset_name} 最优 w_mega={best_w:.2f}, threshold={best_thr:.3f}, ARI={best_ari:.4f}")
    return best_w, best_thr, best_ari


def should_search_fusion_weight(dataset_name: str, use_fusion_here: bool) -> bool:
    return use_fusion_here and SEARCH_SALAMANDER_WEIGHT and dataset_name in FUSION_WEIGHT_SEARCH_DATASETS


def feature_route(dataset_name: str) -> tuple:
    if FEATURE_STRATEGY == 'fusion':
        return True, 'mega'
    if FEATURE_STRATEGY == 'global_mega':
        return False, 'mega'
    if FEATURE_STRATEGY == 'global_miew':
        return False, 'miew'
    if FEATURE_STRATEGY == 'per_dataset_baseline':
        bb = 'mega' if dataset_name in ('SalamanderID2025', 'SeaTurtleID2022') else 'miew'
        return False, bb
    if FEATURE_STRATEGY == 'fusion_salamander_only':
        if dataset_name in ('SalamanderID2025', 'TexasHornedLizards'):
            return True, 'mega'
        bb = 'mega' if dataset_name in ('SalamanderID2025', 'SeaTurtleID2022') else 'miew'
        return False, bb
    raise ValueError(f'feature_route: 未知 FEATURE_STRATEGY={FEATURE_STRATEGY!r}')


def extract_features_pipeline(mega_model, miew_model, dataset, *, dataset_name, use_fusion, single_backbone, use_tta, w_mega=1.0) -> np.ndarray:
    if use_fusion:
        if use_tta:
            feat_mega = extract_features_tta_multiview(mega_model, dataset, size=384, dataset_name=dataset_name)
            feat_miew = extract_features_tta_multiview(miew_model, dataset, size=512, dataset_name=dataset_name)
        else:
            feat_mega = extract_features_single(mega_model, dataset, size=384, tta=False, dataset_name=dataset_name)
            feat_miew = extract_features_single(miew_model, dataset, size=512, tta=False, dataset_name=dataset_name)
        return fuse_with_weight(feat_mega, feat_miew, w_mega)
    size = 384 if single_backbone == 'mega' else 512
    model = mega_model if single_backbone == 'mega' else miew_model
    if use_tta:
        return extract_features_tta_multiview(model, dataset, size, dataset_name=dataset_name)
    return extract_features_single(model, dataset, size=size, tta=False, dataset_name=dataset_name)


# ============================================================
# 微调辅助（保持与 v2 一致）
# ============================================================
def split_by_identity(df: pd.DataFrame, train_ratio: float = 0.8, random_state: int = 42):
    unique_ids = df['identity'].unique()
    train_ids, val_ids = train_test_split(unique_ids, train_size=train_ratio, random_state=random_state)
    return df[df['identity'].isin(train_ids)], df[df['identity'].isin(val_ids)]


def finetune_checkpoint_path(dataset_name: str, backbone: str) -> str:
    safe = dataset_name.replace(os.sep, '_').replace('/', '_')
    return os.path.join(FINETUNE_SAVE_DIR, f'finetuned_{backbone}_{safe}.pth')


def finetune_target_backbone(dataset_name: str) -> str:
    if FEATURE_STRATEGY == 'global_mega':
        return 'mega'
    if FEATURE_STRATEGY == 'global_miew':
        return 'miew'
    return 'mega' if dataset_name in ('SalamanderID2025', 'SeaTurtleID2022') else 'miew'


# ============================================================
# 主流程
# ============================================================
if __name__ == '__main__':
    print(f"device={device}, USE_RETRIEVAL_FOR_LABELED={USE_RETRIEVAL_FOR_LABELED}")

    # ---- 1. 加载数据集 ----
    print("加载数据集...")
    dataset_full = AnimalCLEF2026(root, transform=None, load_label=True, factorize_label=True, check_files=False)
    all_names_raw = dataset_full.df['dataset'].unique().tolist()
    train_datasets, test_datasets = {}, {}

    for name in all_names_raw:
        sub = dataset_full.get_subset(dataset_full.df['dataset'] == name)
        train_mask = sub.df['split'] == 'train'
        test_mask = sub.df['split'] == 'test'
        if train_mask.sum() > 0:
            train_datasets[name] = sub.get_subset(train_mask)
        test_datasets[name] = sub.get_subset(test_mask)

    all_names = list(all_names_raw) if RUN_SUBSETS_ONLY is None else [n for n in RUN_SUBSETS_ONLY if n in all_names_raw]
    print(f"共参与流程 {len(all_names)} 个子数据集: {all_names}")
    for name in all_names:
        n_train = len(train_datasets[name]) if name in train_datasets else 0
        n_test = len(test_datasets[name])
        print(f"  {name}: train={n_train}, test={n_test}")

    # ---- 2. 加载模型 ----
    print(f"\n========== 加载模型（device={device}）==========")
    mega_model = None; miew_model = None
    need_mega = FEATURE_STRATEGY in ('fusion', 'fusion_salamander_only', 'per_dataset_baseline', 'global_mega')
    need_miew = FEATURE_STRATEGY in ('fusion', 'fusion_salamander_only', 'per_dataset_baseline', 'global_miew')
    if need_mega:
        print("  加载 MegaDescriptor-L-384...")
        mega_model = load_mega_model(local_mega_path, device)
    if need_miew:
        print("  加载 MiewID-msv3...")
        miew_model = load_miew_model(local_miew_path, device)

    # ---- 3. 特征提取 ----
    print("\n========== 特征提取 ==========")
    train_features: dict = {}
    test_features: dict = {}
    train_mega_features: dict = {}
    train_miew_features: dict = {}
    test_mega_features: dict = {}
    test_miew_features: dict = {}

    for name in all_names:
        use_fusion_here, bb = feature_route(name)
        print(f"\n[{name}] 提取特征 (TTA={'开' if USE_TTA else '关'})...")

        if should_search_fusion_weight(name, use_fusion_here) and name in train_datasets:
            print(f"  -- train split ({len(train_datasets[name])} 张）--")
            if USE_TTA:
                train_mega_features[name] = extract_features_tta_multiview(mega_model, train_datasets[name], 384, dataset_name=name)
                train_miew_features[name] = extract_features_tta_multiview(miew_model, train_datasets[name], 512, dataset_name=name)
            else:
                train_mega_features[name] = extract_features_single(mega_model, train_datasets[name], size=384, tta=False, dataset_name=name)
                train_miew_features[name] = extract_features_single(miew_model, train_datasets[name], size=512, tta=False, dataset_name=name)
            train_features[name] = fuse_with_weight(train_mega_features[name], train_miew_features[name], 1.0)

            print(f"  -- test split ({len(test_datasets[name])} 张）--")
            if USE_TTA:
                _te_mega = extract_features_tta_multiview(mega_model, test_datasets[name], 384, dataset_name=name)
                _te_miew = extract_features_tta_multiview(miew_model, test_datasets[name], 512, dataset_name=name)
            else:
                _te_mega = extract_features_single(mega_model, test_datasets[name], size=384, tta=False, dataset_name=name)
                _te_miew = extract_features_single(miew_model, test_datasets[name], size=512, tta=False, dataset_name=name)
            test_mega_features[name] = _te_mega
            test_miew_features[name] = _te_miew
            test_features[name] = fuse_with_weight(_te_mega, _te_miew, 1.0)
            continue

        if name in train_datasets:
            print(f"  -- train split ({len(train_datasets[name])} 张) --")
            train_features[name] = extract_features_pipeline(
                mega_model, miew_model, train_datasets[name],
                dataset_name=name, use_fusion=use_fusion_here,
                single_backbone=bb, use_tta=USE_TTA,
            )
        print(f"  -- test split ({len(test_datasets[name])} 张) --")
        test_features[name] = extract_features_pipeline(
            mega_model, miew_model, test_datasets[name],
            dataset_name=name, use_fusion=use_fusion_here,
            single_backbone=bb, use_tta=USE_TTA,
        )

    # ---- 4. 融合权重搜索（有 train 子集）----
    print("\n========== 融合权重搜索 + 聚类参数搜索 ==========")
    best_params: dict = {}

    for name in all_names:
        use_fusion_here, bb = feature_route(name)
        if name not in train_datasets:
            # 无 train，使用 fallback
            thr0 = agglo_threshold_fallback.get(name, FIXED_AGGLOMERATIVE_DISTANCE_THRESHOLD)
            best_params[name] = {'method': 'agglomerative', 'param': thr0}
            print(f"[{name}] 无 train split，使用 fallback Agglo threshold={thr0}")
            continue

        true_labels = np.array(train_datasets[name].df['identity'])

        if should_search_fusion_weight(name, use_fusion_here) and name in train_mega_features:
            print(f"\n[{name}] 联合搜索融合权重 + Agglomerative threshold...")
            best_w, best_thr, best_ari = search_fusion_weight(
                train_mega_features[name], train_miew_features[name], true_labels, dataset_name=name,
            )
            _fusion_best_weights[name] = best_w
            best_params[name] = {'method': 'agglomerative', 'param': best_thr}
            # 用最优权重重新融合 train/test 特征
            train_features[name] = fuse_with_weight(train_mega_features[name], train_miew_features[name], best_w)
            if name in test_mega_features:
                test_features[name] = fuse_with_weight(test_mega_features[name], test_miew_features[name], best_w)
            print(f"[{name}] => Agglomerative threshold={best_thr:.3f} (ARI={best_ari:.4f})")
            continue

        # 单模型路由：搜索聚类参数
        train_sim = compute_similarity(train_features[name])
        best_thr, best_ari_agglo = search_best_agglo_threshold(train_sim, true_labels, dataset_name=name)
        best_eps, best_ari_db = search_best_dbscan_eps(train_sim, true_labels)
        best_mcs, best_ari_hdb = search_best_hdbscan_mcs(train_sim, true_labels)

        candidates = [('dbscan', best_eps, best_ari_db), ('agglomerative', best_thr, best_ari_agglo)]
        if HAS_HDBSCAN:
            candidates.append(('hdbscan', best_mcs, best_ari_hdb))
        best_method, best_param, best_ari = max(candidates, key=lambda x: x[2])
        best_params[name] = {'method': best_method, 'param': best_param}
        print(f"[{name}] => 选用 {best_method} (ARI={best_ari:.4f}, param={best_param})")

    # ---- 5. 阈值校准（仅对有 train 且使用检索的子集）----
    calibrated_thresholds: dict = dict(RETRIEVAL_THRESHOLD)

    if USE_RETRIEVAL_FOR_LABELED and AUTO_CALIBRATE_THRESHOLD:
        print("\n========== 自动校准检索阈值 ==========")
        for name in all_names:
            if name not in train_datasets:
                continue
            # 用 80/20 划分 train 做验证
            train_df = train_datasets[name].df
            unique_ids = train_df['identity'].unique()
            if len(unique_ids) < 5:
                print(f"  [{name}] 个体数太少，跳过阈值校准")
                continue
            gallery_ids, val_ids = train_test_split(unique_ids, train_size=0.8, random_state=42)
            gallery_mask = np.isin(train_df['identity'].values, gallery_ids)
            val_mask = ~gallery_mask

            gallery_feats = train_features[name][gallery_mask]
            val_feats = train_features[name][val_mask]
            gallery_labels_arr = train_df['identity'].values[gallery_mask]
            val_labels_arr = train_df['identity'].values[val_mask]

            opt_thr = calibrate_threshold(
                gallery_feats, gallery_labels_arr,
                val_feats, val_labels_arr,
                dataset_name=name, top_k=RETRIEVAL_TOP_K,
            )
            calibrated_thresholds[name] = opt_thr
            print(f"  [{name}] 校准阈值: {RETRIEVAL_THRESHOLD.get(name, RETRIEVAL_THRESHOLD_DEFAULT):.3f} -> {opt_thr:.3f}")

    # ---- 6. 生成 submission ----
    print("\n========== 生成 submission.csv ==========")
    results = None

    for name in all_names:
        image_ids = test_datasets[name].df['image_id'].values
        test_feats = test_features[name]

        # ★ 有 train 且开启检索 → 检索式识别
        if USE_RETRIEVAL_FOR_LABELED and name in train_datasets:
            train_feats = train_features[name]
            train_labels_arr = train_datasets[name].df['identity'].values
            thr = calibrated_thresholds.get(name, RETRIEVAL_THRESHOLD_DEFAULT)

            final_labels, unknown_mask = retrieval_predict(
                train_feats, train_labels_arr, test_feats,
                dataset_name=name, threshold=thr, top_k=RETRIEVAL_TOP_K,
            )

            # 对 unknown 样本做额外聚类（如果启用）
            if CLUSTER_UNKNOWNS and unknown_mask.any():
                unknown_feats = test_feats[unknown_mask]
                # 已知 identity 的最大编号（用于新 cluster 编号起始）
                known_id_count = len(np.unique(train_labels_arr)) + 10000
                unknown_cluster_labels = cluster_unknown_samples(
                    unknown_feats, name, known_id_count, best_params[name]
                )
                unknown_indices = np.where(unknown_mask)[0]
                for idx, cluster_lbl in zip(unknown_indices, unknown_cluster_labels):
                    final_labels[idx] = f'__new__{cluster_lbl}'

            clusters = [f'cluster_{name}_{lbl}' for lbl in final_labels]
            n_known = int((~unknown_mask).sum())
            n_unknown = int(unknown_mask.sum())
            n_new_clusters = len(np.unique(unknown_cluster_labels)) if (CLUSTER_UNKNOWNS and unknown_mask.any()) else 0
            print(
                f"  {name}: {len(image_ids)} 张，"
                f"已识别={n_known}，unknown={n_unknown}（聚类为 {n_new_clusters} 组新个体）"
            )
        else:
            # 无 train 子集 → 纯聚类
            test_sim = compute_similarity(test_feats)
            p = best_params[name]
            if p['method'] == 'hdbscan' and HAS_HDBSCAN:
                cluster_ids = run_HDBSCAN(test_sim, min_cluster_size=p['param'])
            elif p['method'] == 'agglomerative':
                cluster_ids = run_Agglomerative(test_sim, p['param'], dataset_name=name)
            else:
                cluster_ids = run_DBSCAN(test_sim, eps=p['param'])
            clusters = [f'cluster_{name}_{c}' for c in cluster_ids]
            print(f"  {name}: {len(image_ids)} 张，{len(np.unique(cluster_ids))} 个 cluster（纯聚类）")

        result = pd.DataFrame({'image_id': image_ids, 'cluster': clusters})
        results = pd.concat([results, result], ignore_index=True) if results is not None else result

    results.to_csv('submission.csv', index=False)
    print(f"\n完成！submission.csv 已保存，共 {len(results)} 行。")
