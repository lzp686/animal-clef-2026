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
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

try:
    from hdbscan import HDBSCAN
    HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False
    print("[警告] hdbscan 未安装，将只使用 DBSCAN。建议: pip install hdbscan")

from sklearn.metrics import adjusted_rand_score
from wildlife_datasets.datasets import AnimalCLEF2026
from wildlife_tools.features import DeepFeatures
from wildlife_tools.similarity import CosineSimilarity


# ============================================================
# 路径和设备配置（与 baseline.py 一致：数据在脚本同级目录）
# ============================================================
root = os.path.dirname(os.path.abspath(__file__))
device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size = 32

# 可选：将权重放在项目内 models/ 下则优先离线加载；不存在时 Mega 回退 hf-hub，Miew 回退 Hub
local_mega_path = os.path.join(root, 'models', 'BVRA', 'MegaDescriptor-L-384')
local_miew_path = os.path.join(root, 'models', 'conservationxlabs', 'miewid-msv3')

# 无 train split 时的回退 eps
eps_fallback = {
    'LynxID2025':         0.3,
    'SalamanderID2025':   0.2,
    'SeaTurtleID2022':    0.4,
    'TexasHornedLizards': 0.24,
}

# ============================================================
# 实验开关（按需修改；便于逐项对比融合 / TTA / 标定 / 聚类器）
# ============================================================
# 特征策略（四选一，含义不同，勿与「单模型」混为一谈）：
#   'fusion' — 每个子集均 Mega‖Miew 拼接后再聚类
#   'global_mega' / 'global_miew' — 四个子集共用同一骨干（真·全网单模型）
#   'per_dataset_baseline' — 与 baseline.py 相同：Salamander/海龟→Mega，猞猁/角蜥→Miew；
#       每个子集仍是「一个」骨干，但子集之间不同，且不是拼接融合
# FEATURE_STRATEGY = 'per_dataset_baseline'  # 'fusion' | 'global_mega' | 'global_miew' | 'per_dataset_baseline'
FEATURE_STRATEGY = 'per_dataset_baseline'
# True: 原图 + 水平翻转特征取平均；False: 仅原图
USE_TTA = True

# ============================================================
# DINOv2 配置
# ============================================================
# True: 将 DINOv2 特征加入融合（需 timm >= 0.9；首次运行会从 Hub 下载权重）
USE_DINOV2 = True
# timm model name；可换 'vit_base_patch14_dinov2.lvd142m'（更轻量，768 维）
DINOV2_MODEL_NAME = 'vit_large_patch14_dinov2.lvd142m'   # 输出 1024 维
# DINOv2 输入尺寸（必须是 14 的倍数；518=37×14 为官方推荐）
DINOV2_INPUT_SIZE = 518
# 本地权重目录（留空则从 timm/HF Hub 在线下载）
local_dino_path = os.path.join(root, 'models', 'dinov2_vitl14')

# ============================================================
# 按子集融合策略（可覆盖全局 FEATURE_STRATEGY）
# ============================================================
# key = dataset name（与 df['dataset'] 一致）
# value = 'mega' | 'miew' | 'mega+miew' | 'mega+dino' | 'miew+dino' | 'mega+miew+dino'
# 留空 {} 则所有子集统一走全局 FEATURE_STRATEGY 逻辑（向后兼容）
DATASET_FUSION_OVERRIDE: dict = {
    # 取消注释即生效；建议先跑 per_dataset_baseline 记录 ARI，再按需开启 DINOv2
    'LynxID2025':         'miew',  # 姿态变化大，DINOv2 补充全局结构
    'SalamanderID2025':   'mega+miew',        # 斑纹细节为主，DINOv2 收益不确定
    'SeaTurtleID2022':    'mega',   # 面部鳞片 + 整体形状
    'TexasHornedLizards': 'miew',   # 背部纹理 + 空间形状
}

# ============================================================
# PCA 降维配置
# ============================================================
# True: 拼接后做 PCA 降维（多路融合维度高时强烈建议，缓解高维距离退化）
USE_PCA = True
# 目标维度（int）；None = 自动选保留 95% 方差的最小维数（不超过 PCA_MAX_DIM）
PCA_N_COMPONENTS = 512          # 推荐范围：256~1024
PCA_MAX_DIM = 512               # PCA_N_COMPONENTS=None 时的安全上限
# True: PCA 在 train+test 合并后 fit（数据更多，更稳定）
# False: 只在 train 上 fit 再 transform test（严格防数据泄漏；无 train 时自动退回 True）
PCA_FIT_ON_ALL = True

# ---------- 图像预处理（送入 MegaDescriptor / MiewID 之前；可逐项关闭做对比）----------
# MegaDetector 动物框裁剪（md_v*.pt 等；经 YOLOv5 torch.hub 或见 YOLO_CROP_ENGINE）；关闭则整图
USE_MEGADETECTOR_CROP = True
# LAB 空间 CLAHE，统一亮度/对比度
USE_CLAHE_LIGHTING = False
# Unsharp mask 式纹理锐化
USE_TEXTURE_SHARPEN = False
# True: 等比缩放 + 居中填充至 size×size；False: 直接 Resize 到 size×size（可能变形，与 baseline 接近）
USE_LETTERBOX_TO_INPUT = False

# 裁剪检测权重：MegaDetector md_v1000*.pt 为 YOLOv5，不能用 ultralytics.YOLO()，见下 YOLO_CROP_ENGINE
YOLO_CROP_WEIGHT = 'md_v1000.0.0-redwood.pt'
YOLO_CROP_CONF = 0.25
YOLO_CROP_MARGIN = 0.05
# 'ultralytics' — 仅 ultralytics.YOLO（yolo11n.pt 等）；'yolov5_hub' — torch.hub 加载 YOLOv5 自定义权重
# 'auto' — 若文件名含 md_v/megadetector 等则用 yolov5_hub，否则 ultralytics
YOLO_CROP_ENGINE = 'auto'
# yolov5_hub 时需本地 ultralytics/yolov5 仓库（含 hubconf.py）；留空则用环境变量 YOLOV5_REPO 或 <root>/yolov5
YOLOV5_LOCAL_REPO = ''
# 仅 YOLO_CROP_ENGINE='ultralytics' 且 COCO 预训练权重时生效：只在这些类别里取最高置信度框（动物检测常用）
# COCO: 14=bird … 23=giraffe。设为 None 则不按类别过滤（可能框到人/车）。MegaDetector(md_v*) 走 yolov5_hub，固定 animal=0，忽略本项
YOLO_CROP_CLASSES = [14, 15, 16, 17, 18, 19, 20, 21, 22, 23]

# True: 在有 train 的子集上，用真实 identity 做网格搜索（eps / min_cluster_size）
# False: 不搜参，使用 FIXED_DBSCAN_EPS 与 FIXED_HDBSCAN_MCS（无 train 时仍用 eps_fallback）
GRID_SEARCH_ON_TRAIN = True
# True: 在 train 上比较 DBSCAN 与 HDBSCAN 的 ARI，选较高者（需 GRID_SEARCH_ON_TRAIN=True 才有意义）
# False: 强制使用 FORCED_CLUSTER_METHOD（'dbscan' | 'hdbscan'）
AUTO_PICK_DBSCAN_OR_HDBSCAN = True
FORCED_CLUSTER_METHOD = 'hdbscan'  # 'dbscan' | 'hdbscan'

# GRID_SEARCH_ON_TRAIN=False 时的固定聚类参数（有 train 时用；无 train 的 DBSCAN 仍优先 eps_fallback[name]）
FIXED_DBSCAN_EPS = 0.3
FIXED_HDBSCAN_MIN_CLUSTER_SIZE = 2


# ============================================================
# Fix 1: MiewID 包装器
# ============================================================
class MiewIDWrapper(nn.Module):
    """
    将 HuggingFace AutoModel 包装成 timm 风格接口：
      forward(x: Tensor) -> Tensor  shape=(B, D)
    """
    def __init__(self, base_model):
        super().__init__()
        self.model = base_model

    def forward(self, x):
        if hasattr(self.model, 'get_embeddings'):
            return self.model.get_embeddings(x)

        # 兼容两类 forward 签名：
        # 1) forward(x)（位置参数）
        # 2) forward(pixel_values=x)（HF 风格关键字参数）
        try:
            out = self.model(x)
        except TypeError:
            out = self.model(pixel_values=x)

        # 1) 直接返回 Tensor 的模型
        if isinstance(out, torch.Tensor):
            if out.ndim == 3:
                return out.mean(dim=1)
            if out.ndim >= 2:
                return out

        if hasattr(out, 'pooler_output') and out.pooler_output is not None:
            return out.pooler_output

        if hasattr(out, 'last_hidden_state'):
            return out.last_hidden_state.mean(dim=1)

        # 2) tuple/list 输出
        if isinstance(out, (tuple, list)):
            for v in out:
                if isinstance(v, torch.Tensor) and v.ndim >= 2:
                    return v.mean(dim=1) if v.ndim == 3 else v

        # 3) dict / ModelOutput 输出
        if isinstance(out, dict) or hasattr(out, 'values'):
            for v in out.values():
                if isinstance(v, torch.Tensor) and v.ndim >= 2:
                    return v.mean(dim=1) if v.ndim == 3 else v

        raise RuntimeError("MiewIDWrapper: 无法从模型输出中提取嵌入向量")


# ============================================================
# Fix 2: MegaDescriptor 加载
# ============================================================
def load_mega_model(local_path: str, device: str):
    for fname in ('model.safetensors', 'pytorch_model.bin'):
        weight_file = os.path.join(local_path, fname)
        if os.path.isfile(weight_file):
            print(f"    找到本地权重: {fname}")
            try:
                model = timm.create_model(
                    'swin_large_patch4_window12_384',
                    pretrained=True,
                    pretrained_cfg_overlay=dict(file=weight_file),
                    num_classes=0,
                )
                model = model.eval().to(device)
                print("    pretrained_cfg_overlay 加载成功")
                return model
            except Exception as e:
                print(f"    pretrained_cfg_overlay 加载失败: {e}")
            break

    print("    回退到 hf-hub 在线加载...")
    model = timm.create_model(
        'hf-hub:BVRA/MegaDescriptor-L-384',
        pretrained=True,
        num_classes=0,
    )
    return model.eval().to(device)


# ============================================================
# Fix 3: 离线上下文管理器 + MiewID 加载
# ============================================================
@contextlib.contextmanager
def _offline_env():
    """
    临时将 HuggingFace Hub / timm 切换到纯本地离线模式，
    防止 MiewID 内部的 timm.create_model(pretrained=True) 发起网络请求。
    退出 with 块后自动恢复原始环境变量。
    """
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
    """优先从本地目录加载 MiewID-msv3；若无有效快照则与 baseline 一样从 Hub 加载。"""
    if _hf_snapshot_ready(local_path):
        try:
            with _offline_env():
                base = AutoModel.from_pretrained(
                    local_path,
                    trust_remote_code=True,
                    local_files_only=True,
                )
            model = MiewIDWrapper(base).eval().to(device)
            print(f"    MiewID 从本地加载: {local_path}")
            return model
        except Exception as e:
            print(f"    本地 MiewID 加载失败 ({e})，回退到 HuggingFace Hub...")

    base = AutoModel.from_pretrained(
        'conservationxlabs/miewid-msv3',
        trust_remote_code=True,
    )
    model = MiewIDWrapper(base).eval().to(device)
    print("    MiewID 从 HuggingFace Hub 加载（与 baseline 一致）")
    return model


# ============================================================
# Fix New: DINOv2 加载
# ============================================================
def load_dino_model(local_path: str, model_name: str, device: str):
    """
    加载 DINOv2 模型（通过 timm）。
    优先尝试从本地目录加载权重；若无有效文件则直接用 timm Hub 在线拉取。
    返回 eval 模式的模型，forward(x) -> (B, D) 嵌入向量。
    """
    # 尝试本地加载（需将 timm 格式权重放在 local_path/model.safetensors 或 pytorch_model.bin）
    for fname in ('model.safetensors', 'pytorch_model.bin'):
        weight_file = os.path.join(local_path, fname)
        if os.path.isfile(weight_file):
            print(f"    找到本地 DINOv2 权重: {fname}")
            try:
                model = timm.create_model(
                    model_name,
                    pretrained=True,
                    pretrained_cfg_overlay=dict(file=weight_file),
                    num_classes=0,
                )
                model = model.eval().to(device)
                print(f"    DINOv2 本地加载成功 ({model_name})")
                return model
            except Exception as e:
                print(f"    本地 DINOv2 加载失败 ({e})，回退到 Hub...")
            break

    print(f"    DINOv2 从 timm Hub 在线加载: {model_name}")
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    return model.eval().to(device)


# ============================================================
# 工具函数
# ============================================================
def relabel_negatives(labels: np.ndarray) -> np.ndarray:
    """将 DBSCAN/HDBSCAN 的噪声点（label=-1）各自分配唯一 ID。"""
    labels = np.array(labels, dtype=int)
    neg_idx = np.where(labels == -1)[0]
    if len(neg_idx) == 0:
        return labels
    start = labels.max() + 1
    labels[neg_idx] = np.arange(start, start + len(neg_idx))
    return labels


def _distance_matrix(similarity: np.ndarray) -> np.ndarray:
    """将余弦相似度矩阵转换为 [0,1] 距离矩阵（供 precomputed metric 使用）。"""
    sim = np.maximum(similarity, 0)
    max_val = sim.max()
    if max_val == 0:
        return np.ones_like(sim, dtype=np.float64)
    dist = (max_val - sim) / max_val
    np.fill_diagonal(dist, 0.0)
    return dist.astype(np.float64)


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


# ===================== YOLO 裁剪（Ultralytics 或 YOLOv5 torch.hub）+ 图像预处理 =====================
_yolo_crop_model = None
_yolov5_hub_crop_model = None
_crop_engine_resolved = None


def _yolo_crop_weight_path() -> str:
    w = str(YOLO_CROP_WEIGHT).strip()
    if os.path.isfile(w):
        return w
    p = os.path.join(root, w)
    if os.path.isfile(p):
        return p
    return w


def _resolved_crop_engine() -> str:
    """'ultralytics' | 'yolov5_hub'。"""
    e = (YOLO_CROP_ENGINE or 'auto').strip().lower()
    if e not in ('auto', 'ultralytics', 'yolov5_hub'):
        raise ValueError("YOLO_CROP_ENGINE 必须是 'ultralytics' | 'yolov5_hub' | 'auto'")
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
        print(f'    [YOLO crop] 本地 YOLOv5 torch.hub: {local_repo}')
        m = torch.hub.load(
            local_repo, 'custom', path=wpath, device=dev, source='local', trust_repo=True,
        )
    else:
        try:
            print('    [YOLO crop] torch.hub ultralytics/yolov5（需网络或已缓存）…')
            m = torch.hub.load(
                'ultralytics/yolov5', 'custom', path=wpath, device=dev, trust_repo=True,
            )
        except RuntimeError as e:
            msg = str(e).lower()
            if 'internet' in msg or 'cache' in msg or 'could not be found' in msg:
                raise RuntimeError(
                    'YOLOv5 裁剪需本地 yolov5 仓库。请 clone https://github.com/ultralytics/yolov5 到 '
                    f'{os.path.join(root, "yolov5")} 或设置 YOLOV5_REPO / YOLOV5_LOCAL_REPO。\n'
                    f'原始错误: {e}'
                ) from e
            raise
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
    """MegaDetector(md_v*)：三分类里 animal=0。其它 YOLOv5 自定义权重：用 YOLO_CROP_CLASSES 或 None（不筛类）。"""
    bn = os.path.basename(str(wpath)).lower()
    if 'md_v' in bn or 'megadetector' in bn or 'mdv' in bn:
        return [0]
    if YOLO_CROP_CLASSES is not None and len(YOLO_CROP_CLASSES) > 0:
        return list(YOLO_CROP_CLASSES)
    return None


def _get_ultralytics_crop_model():
    global _yolo_crop_model
    if _yolo_crop_model is None:
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise RuntimeError('Ultralytics 裁剪需要: pip install ultralytics') from e
        w = _yolo_crop_weight_path()
        print(f'    [YOLO crop] Ultralytics YOLO: {w}')
        _yolo_crop_model = YOLO(w)
    return _yolo_crop_model


def _get_yolov5_hub_crop_model():
    global _yolov5_hub_crop_model
    if _yolov5_hub_crop_model is None:
        wpath = _yolo_crop_weight_path()
        if not os.path.isfile(wpath):
            raise FileNotFoundError(
                f'YOLOv5 裁剪权重未找到: {wpath}（将 YOLO_CROP_WEIGHT 设为绝对路径或放到 {root}）'
            )
        _yolov5_hub_crop_model = _load_yolov5_hub_custom(wpath)
    return _yolov5_hub_crop_model


def _pil_rgb_uint8_hwc(pil_img: Image.Image) -> np.ndarray:
    """RGB、HWC、uint8、内存连续（与 MegaDetector PTDetector 中 PIL→np 一致）。"""
    arr = np.asarray(pil_img.convert('RGB'), dtype=np.uint8)
    return np.ascontiguousarray(arr)


def _yolo_crop(pil_img: Image.Image) -> Image.Image:
    """ultralytics.predict 或 YOLOv5 hub 推理，取置信度最高框扩边裁剪。"""
    w, h = pil_img.size
    margin = YOLO_CROP_MARGIN
    eng = _crop_engine()
    wpath = _yolo_crop_weight_path()
    rgb_pil = pil_img.convert('RGB')

    if eng == 'yolov5_hub':
        det = _get_yolov5_hub_crop_model()
        bn = os.path.basename(str(wpath)).lower()
        # MegaDetector 官方推理管线使用 RGB numpy，不做 BGR 翻转；其它 YOLOv5 自定义权重按 OpenCV 惯例用 BGR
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
        det = _get_ultralytics_crop_model()
        dev = 0 if device == 'cuda' else 'cpu'
        # 直接传 PIL RGB，由 Ultralytics 内部做与训练一致的预处理；避免 ndarray 的 BGR/RGB 约定歧义
        kw = dict(source=rgb_pil, conf=YOLO_CROP_CONF, verbose=False, device=dev)
        if YOLO_CROP_CLASSES is not None and len(YOLO_CROP_CLASSES) > 0:
            kw['classes'] = list(YOLO_CROP_CLASSES)
        res = det.predict(**kw)[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return pil_img
        confs = boxes.conf.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        best_i = int(np.argmax(confs))
        x1, y1, x2, y2 = map(float, xyxy[best_i])

    x1i = max(0, int(x1 - w * margin))
    y1i = max(0, int(y1 - h * margin))
    x2i = min(w, int(x2 + w * margin))
    y2i = min(h, int(y2 + h * margin))
    if x2i <= x1i or y2i <= y1i:
        return pil_img
    return pil_img.crop((x1i, y1i, x2i, y2i))


def _clahe_lighting(pil_img: Image.Image) -> Image.Image:
    img_np = cv2.cvtColor(np.asarray(pil_img.convert('RGB')), cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(img_np)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    merged = cv2.merge((l_ch, a_ch, b_ch))
    rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb)


def _texture_sharpen(pil_img: Image.Image) -> Image.Image:
    img_np = np.asarray(pil_img.convert('RGB')).astype(np.float32)
    blurred = cv2.GaussianBlur(img_np, (0, 0), 1.2)
    sharp = cv2.addWeighted(img_np, 1.1, blurred, -0.1, 0.0)
    sharp_u8 = np.clip(sharp, 0, 255).astype(np.uint8)
    return Image.fromarray(sharp_u8)


def animal_preprocess_pipeline(img: Image.Image) -> Image.Image:
    """
    像素级预处理：可选 MegaDetector 动物框裁剪（YOLO_CROP_WEIGHT，见 YOLO_CROP_ENGINE）、CLAHE、锐化。
    几何缩放（letterbox 或拉伸）在 transform 里单独做，便于与骨干输入尺寸对齐。
    """
    out = img.convert('RGB')
    if USE_MEGADETECTOR_CROP:
        out = _yolo_crop(out)
    if USE_CLAHE_LIGHTING:
        out = _clahe_lighting(out)
    if USE_TEXTURE_SHARPEN:
        out = _texture_sharpen(out)
    return out


def resize_letterbox_square(img: Image.Image, target_size: int) -> Image.Image:
    """等比缩放，居中填充灰色到 target_size（与 MegaDescriptor 384 / MiewID 512 等输入一致）。"""
    img = img.convert('RGB')
    w, h = img.size
    if w <= 0 or h <= 0:
        return Image.new('RGB', (target_size, target_size), (128, 128, 128))
    scale = target_size / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    img = img.resize((new_w, new_h), Image.BICUBIC)
    canvas = Image.new('RGB', (target_size, target_size), (128, 128, 128))
    canvas.paste(img, ((target_size - new_w) // 2, (target_size - new_h) // 2))
    return canvas


def _build_geom_transform(target_size: int):
    if USE_LETTERBOX_TO_INPUT:
        return T.Lambda(lambda im: resize_letterbox_square(im, target_size))
    return T.Resize((target_size, target_size), interpolation=T.InterpolationMode.BICUBIC)


def _maybe_preprocess_lambda():
    if USE_MEGADETECTOR_CROP or USE_CLAHE_LIGHTING or USE_TEXTURE_SHARPEN:
        return T.Lambda(animal_preprocess_pipeline)
    return T.Lambda(lambda im: im.convert('RGB'))

# ============================================================
# Fix 4: 特征提取（深拷贝防止 set_transform 污染）
# ============================================================
def _extract_once(model, dataset_copy, transform, device, batch_size):
    """用给定 transform 提取特征，返回 L2 归一化后的 ndarray。"""
    dataset_copy.set_transform(transform)
    extractor = DeepFeatures(
        model=model, device=device,
        batch_size=batch_size, num_workers=0
    )
    feats = np.array(extractor(dataset_copy))
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return feats / norms


def extract_features_single(model, dataset, size: int, tta: bool = True) -> np.ndarray:
    """单模型特征提取，支持 TTA（水平翻转均值）。返回 L2 归一化特征。"""
    pre = _maybe_preprocess_lambda()
    geom = _build_geom_transform(size)
    base_tf = T.Compose([
        pre,
        geom,
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    flip_tf = T.Compose([
        pre,
        geom,
        T.RandomHorizontalFlip(p=1.0),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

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


def _l2_normalize(feats: np.ndarray) -> np.ndarray:
    """对每行做 L2 归一化。"""
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return feats / norms


def _resolve_fusion_strategy(dataset_name: str, use_fusion: bool, per_dataset_bb: bool, global_bb: str) -> str:
    """
    返回该子集实际使用的融合策略字符串，例如 'mega+miew+dino'。

    优先级：
      1. DATASET_FUSION_OVERRIDE[dataset_name]（显式指定）
      2. 全局 FEATURE_STRATEGY 映射
    """
    if dataset_name in DATASET_FUSION_OVERRIDE:
        return DATASET_FUSION_OVERRIDE[dataset_name]

    if use_fusion:
        # 全局 fusion 模式：Mega+Miew，若 USE_DINOV2 则加 dino
        return 'mega+miew+dino' if USE_DINOV2 else 'mega+miew'

    if per_dataset_bb:
        bb = backbone_for_dataset_baseline(dataset_name)
        # per_dataset_baseline 模式：单骨干，不自动加 DINOv2（需 override 显式启用）
        return bb   # 'mega' or 'miew'

    # global single backbone
    return global_bb


def backbone_for_dataset_baseline(dataset_name: str) -> str:
    """与 baseline.py 一致：按子集选 Mega 或 Miew（非融合）。"""
    if dataset_name in ('SalamanderID2025', 'SeaTurtleID2022'):
        return 'mega'
    if dataset_name in ('LynxID2025', 'TexasHornedLizards'):
        return 'miew'
    raise ValueError(f'未知子数据集 {dataset_name!r}，无法按 baseline 分配骨干')


def extract_fused_features(
    mega_model, miew_model, dino_model, dataset,
    strategy: str,
    tta: bool = True,
) -> np.ndarray:
    """
    按 strategy 字符串拼接各骨干特征，每路单独 L2 归一化后拼接，再整体 L2 归一化。

    strategy 格式：骨干名用 '+' 连接，例如：
        'mega'  |  'miew'  |  'mega+miew'  |  'mega+dino'  |  'mega+miew+dino'
    """
    parts = [s.strip() for s in strategy.split('+')]
    feat_list = []

    if 'mega' in parts:
        if mega_model is None:
            raise RuntimeError("strategy 包含 'mega' 但 mega_model 未加载，请检查 FEATURE_STRATEGY / need_mega。")
        print("    提取 MegaDescriptor 特征...")
        feat_list.append(_l2_normalize(extract_features_single(mega_model, dataset, size=384, tta=tta)))

    if 'miew' in parts:
        if miew_model is None:
            raise RuntimeError("strategy 包含 'miew' 但 miew_model 未加载，请检查 FEATURE_STRATEGY / need_miew。")
        print("    提取 MiewID 特征...")
        feat_list.append(_l2_normalize(extract_features_single(miew_model, dataset, size=512, tta=tta)))

    if 'dino' in parts:
        if dino_model is None:
            raise RuntimeError("strategy 包含 'dino' 但 dino_model 未加载，请确认 USE_DINOV2=True。")
        print("    提取 DINOv2 特征...")
        feat_list.append(_l2_normalize(extract_features_single(dino_model, dataset, size=DINOV2_INPUT_SIZE, tta=tta)))

    if not feat_list:
        raise ValueError(f"无法解析融合策略: {strategy!r}，支持的骨干名为 'mega'、'miew'、'dino'。")

    if len(feat_list) == 1:
        return feat_list[0]

    fused = np.concatenate(feat_list, axis=1)
    return _l2_normalize(fused)


def apply_pca(
    train_feats: np.ndarray | None,
    test_feats: np.ndarray,
    fit_on_all: bool,
) -> tuple:
    """
    对特征做 PCA 降维。
    返回 (train_feats_reduced | None, test_feats_reduced)，均经过 L2 归一化。

    fit_on_all=True:  在 train+test 合并后 fit（无 train 时强制此路）
    fit_on_all=False: 只在 train 上 fit，再 transform test
    """
    n_components = PCA_N_COMPONENTS

    # 确定维度
    n_samples_total = (len(train_feats) if train_feats is not None else 0) + len(test_feats)
    raw_dim = test_feats.shape[1]

    if n_components is None:
        n_components = min(PCA_MAX_DIM, raw_dim, n_samples_total - 1)
        print(f"    PCA 自动维度（保留 95% 方差，上限 {PCA_MAX_DIM}）...")
        pca = PCA(n_components=0.95, svd_solver='full')
        # 先 fit 一遍确定实际维数，再裁到上限
    else:
        n_components = min(n_components, raw_dim, n_samples_total - 1)
        pca = PCA(n_components=n_components, svd_solver='auto')

    if train_feats is None or fit_on_all:
        # 合并 fit
        if train_feats is not None:
            all_feats = np.vstack([train_feats, test_feats])
        else:
            all_feats = test_feats
        pca.fit(all_feats)
        actual_dim = pca.n_components_
        if PCA_N_COMPONENTS is None:
            actual_dim = min(actual_dim, PCA_MAX_DIM)
            if actual_dim < pca.n_components_:
                pca = PCA(n_components=actual_dim, svd_solver='auto').fit(all_feats)
        print(f"    PCA: {raw_dim}→{actual_dim} 维（fit on train+test, 解释方差={pca.explained_variance_ratio_.sum():.3f}）")
        train_out = _l2_normalize(pca.transform(train_feats)) if train_feats is not None else None
        test_out  = _l2_normalize(pca.transform(test_feats))
    else:
        # 只在 train 上 fit
        pca.fit(train_feats)
        actual_dim = pca.n_components_
        if PCA_N_COMPONENTS is None:
            actual_dim = min(actual_dim, PCA_MAX_DIM)
            if actual_dim < pca.n_components_:
                pca = PCA(n_components=actual_dim, svd_solver='auto').fit(train_feats)
        print(f"    PCA: {raw_dim}→{actual_dim} 维（fit on train only, 解释方差={pca.explained_variance_ratio_.sum():.3f}）")
        train_out = _l2_normalize(pca.transform(train_feats))
        test_out  = _l2_normalize(pca.transform(test_feats))

    return train_out, test_out


def extract_features_pipeline(
    mega_model, miew_model, dino_model, dataset,
    *,
    dataset_name: str,
    use_fusion: bool,
    per_dataset_bb: bool,
    global_bb: str,
    use_tta: bool,
) -> np.ndarray:
    """
    按 dataset_name 解析融合策略，提取并拼接特征后返回 L2 归一化特征矩阵。
    注意：PCA 需要 train+test 联合处理，因此 PCA 在主流程中单独调用 apply_pca()。
    """
    strategy = _resolve_fusion_strategy(dataset_name, use_fusion, per_dataset_bb, global_bb)
    print(f"    融合策略: {strategy!r}")
    return extract_fused_features(mega_model, miew_model, dino_model, dataset,
                                  strategy=strategy, tta=use_tta)


# ============================================================
# Fix 5: 余弦相似度计算（健壮的 dict 解包）
# ============================================================
def compute_similarity(features: np.ndarray) -> np.ndarray:
    """计算余弦相似度矩阵，返回 ndarray。"""
    matcher = CosineSimilarity()
    sim = matcher(features, features)
    if isinstance(sim, dict):
        sim = next(iter(sim.values()))
    return np.array(sim, dtype=np.float64)


# ============================================================
# 参数搜索
# ============================================================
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


# ============================================================
# 主流程
# ============================================================
if __name__ == '__main__':
    _allowed_feat = ('fusion', 'global_mega', 'global_miew', 'per_dataset_baseline')
    if FEATURE_STRATEGY not in _allowed_feat:
        raise ValueError(f"FEATURE_STRATEGY 必须是 {_allowed_feat} 之一，收到: {FEATURE_STRATEGY!r}")

    use_fusion = FEATURE_STRATEGY == 'fusion'
    per_dataset_bb = FEATURE_STRATEGY == 'per_dataset_baseline'
    if FEATURE_STRATEGY == 'global_mega':
        global_bb = 'mega'
    elif FEATURE_STRATEGY == 'global_miew':
        global_bb = 'miew'
    else:
        global_bb = 'mega'  # fusion / per_dataset 下由分支决定，此处仅占位

    print("\n========== 当前实验开关 ==========")
    print(f"  FEATURE_STRATEGY={FEATURE_STRATEGY!r}")
    if per_dataset_bb:
        print("    （按子集 baseline 路由：非融合，但子集间骨干不同）")
    print(f"  USE_TTA={USE_TTA}")
    print("  图像预处理:")
    print(f"    USE_MEGADETECTOR_CROP={USE_MEGADETECTOR_CROP}")
    print(f"    USE_CLAHE_LIGHTING={USE_CLAHE_LIGHTING}")
    print(f"    USE_TEXTURE_SHARPEN={USE_TEXTURE_SHARPEN}")
    print(f"    USE_LETTERBOX_TO_INPUT={USE_LETTERBOX_TO_INPUT}")
    if USE_MEGADETECTOR_CROP:
        _yw = _yolo_crop_weight_path()
        _eng = _resolved_crop_engine()
        print(f"    YOLO_CROP_ENGINE={YOLO_CROP_ENGINE!r} => 实际后端 {_eng!r}")
        print(f"    YOLO_CROP_WEIGHT={_yw!r} YOLO_CROP_CONF={YOLO_CROP_CONF}")
        if _eng == 'ultralytics':
            print(f"    YOLO_CROP_CLASSES={YOLO_CROP_CLASSES}")
        else:
            print(f"    （yolov5_hub + MegaDetector 权重：仅使用 animal 类 id=0）")
            _yr = _resolve_yolov5_repo_dir()
            if _yr:
                print(f"    本地 YOLOv5: {_yr}")
            else:
                print(f"    未找到本地 yolov5，将尝试在线 hub（离线请放到 {os.path.join(root, 'yolov5')}）")
        _looks_local = os.path.isabs(_yw) or (os.path.dirname(_yw) not in ('', '.'))
        if _looks_local and not os.path.isfile(_yw):
            raise FileNotFoundError(f"USE_MEGADETECTOR_CROP=True 但本地权重不存在: {_yw}")
        if _eng == 'yolov5_hub' and not os.path.isfile(_yw):
            raise FileNotFoundError(
                f"yolov5_hub 需要权重文件在磁盘上: {_yw}（相对名请放在脚本目录 {root}）"
            )
    print(f"  GRID_SEARCH_ON_TRAIN={GRID_SEARCH_ON_TRAIN}")
    print(f"  AUTO_PICK_DBSCAN_OR_HDBSCAN={AUTO_PICK_DBSCAN_OR_HDBSCAN}, "
          f"FORCED_CLUSTER_METHOD={FORCED_CLUSTER_METHOD!r}")
    print(f"  USE_DINOV2={USE_DINOV2}  model={DINOV2_MODEL_NAME!r}  input_size={DINOV2_INPUT_SIZE}")
    print(f"  USE_PCA={USE_PCA}  n_components={PCA_N_COMPONENTS}  fit_on_all={PCA_FIT_ON_ALL}")
    if DATASET_FUSION_OVERRIDE:
        print(f"  DATASET_FUSION_OVERRIDE={DATASET_FUSION_OVERRIDE}")
    if not AUTO_PICK_DBSCAN_OR_HDBSCAN and FORCED_CLUSTER_METHOD not in ('dbscan', 'hdbscan'):
        raise ValueError("FORCED_CLUSTER_METHOD 必须为 'dbscan' 或 'hdbscan'")
    if FORCED_CLUSTER_METHOD == 'hdbscan' and not HAS_HDBSCAN:
        raise RuntimeError("FORCED_CLUSTER_METHOD='hdbscan' 需要安装 hdbscan：pip install hdbscan")


    # ---- 1. 加载数据集 ----
    print("加载数据集...")
    dataset_full = AnimalCLEF2026(
        root,
        transform=None,
        load_label=True,
        factorize_label=True,
        check_files=False,
    )

    all_names = dataset_full.df['dataset'].unique().tolist()
    train_datasets, test_datasets = {}, {}

    for name in all_names:
        sub = dataset_full.get_subset(dataset_full.df['dataset'] == name)
        train_mask = sub.df['split'] == 'train'
        test_mask  = sub.df['split'] == 'test'
        if train_mask.sum() > 0:
            train_datasets[name] = sub.get_subset(train_mask)
        test_datasets[name] = sub.get_subset(test_mask)

    print(f"共 {len(all_names)} 个子数据集: {all_names}")
    for name in all_names:
        n_train = len(train_datasets[name]) if name in train_datasets else 0
        n_test  = len(test_datasets[name])
        print(f"  {name}: train={n_train}, test={n_test}")

    # ---- 2. 加载模型 ----
    print(f"\n========== 加载模型（device={device}）==========")

    mega_model = None
    miew_model = None
    dino_model = None

    # 分析所有子集的融合策略，决定需要加载哪些模型
    _all_strategies = set()
    for name in all_names:
        s = _resolve_fusion_strategy(
            name,
            use_fusion=FEATURE_STRATEGY == 'fusion',
            per_dataset_bb=FEATURE_STRATEGY == 'per_dataset_baseline',
            global_bb=global_bb,
        )
        _all_strategies.add(s)

    need_mega = any('mega' in s for s in _all_strategies)
    need_miew = any('miew' in s for s in _all_strategies)
    need_dino = USE_DINOV2 and any('dino' in s for s in _all_strategies)

    if need_mega:
        print("  加载 MegaDescriptor-L-384...")
        mega_model = load_mega_model(local_mega_path, device)
    if need_miew:
        print("  加载 MiewID-msv3...")
        miew_model = load_miew_model(local_miew_path, device)
    if need_dino:
        print(f"  加载 DINOv2 ({DINOV2_MODEL_NAME})...")
        dino_model = load_dino_model(local_dino_path, DINOV2_MODEL_NAME, device)

    # ---- 3. 特征提取 ----
    print("\n========== 特征提取 ==========")
    train_features: dict[str, np.ndarray] = {}
    test_features:  dict[str, np.ndarray] = {}

    if use_fusion:
        feat_desc = '双模型融合（Mega+Miew）或三模型（+DINOv2）'
    elif per_dataset_bb:
        feat_desc = '按子集 baseline 路由（可被 DATASET_FUSION_OVERRIDE 覆盖）'
    else:
        feat_desc = f'全局单骨干 ({global_bb})'

    for name in all_names:
        strategy = _resolve_fusion_strategy(name, use_fusion, per_dataset_bb, global_bb)
        print(f"\n[{name}] 提取特征 (策略={strategy!r}, TTA={'开' if USE_TTA else '关'})...")
        if name in train_datasets:
            print(f"  -- train split ({len(train_datasets[name])} 张) --")
            train_features[name] = extract_features_pipeline(
                mega_model, miew_model, dino_model, train_datasets[name],
                dataset_name=name,
                use_fusion=use_fusion,
                per_dataset_bb=per_dataset_bb,
                global_bb=global_bb,
                use_tta=USE_TTA,
            )
        print(f"  -- test split ({len(test_datasets[name])} 张) --")
        test_features[name] = extract_features_pipeline(
            mega_model, miew_model, dino_model, test_datasets[name],
            dataset_name=name,
            use_fusion=use_fusion,
            per_dataset_bb=per_dataset_bb,
            global_bb=global_bb,
            use_tta=USE_TTA,
        )

    # ---- 3b. PCA 降维（多路融合时缓解高维距离退化）----
    if USE_PCA:
        print("\n========== PCA 降维 ==========")
        for name in all_names:
            raw_dim = test_features[name].shape[1]
            target = PCA_N_COMPONENTS or PCA_MAX_DIM
            if raw_dim <= target:
                print(f"  [{name}] 跳过 PCA（特征维度 {raw_dim} ≤ 目标 {target}）")
                continue
            print(f"  [{name}] 原始维度={raw_dim}...")
            tr_feats = train_features.get(name, None)
            fit_all = PCA_FIT_ON_ALL or (tr_feats is None)
            tr_out, te_out = apply_pca(tr_feats, test_features[name], fit_on_all=fit_all)
            if tr_out is not None:
                train_features[name] = tr_out
            test_features[name] = te_out

    # ---- 4. 参数搜索 ----
    print("\n========== 参数搜索 ==========")
    best_params: dict[str, dict] = {}

    for name in all_names:
        if name not in train_datasets:
            fallback_eps = eps_fallback.get(name, FIXED_DBSCAN_EPS)
            method = FORCED_CLUSTER_METHOD if not AUTO_PICK_DBSCAN_OR_HDBSCAN else 'dbscan'
            if method == 'hdbscan' and HAS_HDBSCAN:
                print(f"[{name}] 无 train split，使用 HDBSCAN mcs={FIXED_HDBSCAN_MIN_CLUSTER_SIZE}")
                best_params[name] = {'method': 'hdbscan', 'param': FIXED_HDBSCAN_MIN_CLUSTER_SIZE}
            else:
                if method == 'hdbscan' and not HAS_HDBSCAN:
                    print(f"[{name}] 无 train 且需 HDBSCAN 但未安装，回退 DBSCAN eps={fallback_eps}")
                else:
                    print(f"[{name}] 无 train split，使用回退参数 eps={fallback_eps}")
                best_params[name] = {'method': 'dbscan', 'param': fallback_eps}
            continue

        true_labels = np.array(train_datasets[name].df['identity'])
        train_sim   = compute_similarity(train_features[name])

        if not GRID_SEARCH_ON_TRAIN:
            eps_use = eps_fallback.get(name, FIXED_DBSCAN_EPS)
            mcs_use = FIXED_HDBSCAN_MIN_CLUSTER_SIZE
            if not AUTO_PICK_DBSCAN_OR_HDBSCAN:
                if FORCED_CLUSTER_METHOD == 'hdbscan' and HAS_HDBSCAN:
                    best_params[name] = {'method': 'hdbscan', 'param': mcs_use}
                    print(f"[{name}] 未搜参，强制 HDBSCAN mcs={mcs_use}")
                else:
                    best_params[name] = {'method': 'dbscan', 'param': eps_use}
                    print(f"[{name}] 未搜参，强制 DBSCAN eps={eps_use}")
                continue
            if AUTO_PICK_DBSCAN_OR_HDBSCAN and HAS_HDBSCAN:
                pred_d = run_DBSCAN(train_sim, eps_use)
                pred_h = run_HDBSCAN(train_sim, min_cluster_size=mcs_use)
                best_ari_db = adjusted_rand_score(true_labels, pred_d)
                best_ari_hdb = adjusted_rand_score(true_labels, pred_h)
                print(f"[{name}] 固定参数 DBSCAN eps={eps_use:.2f}, ARI={best_ari_db:.4f}")
                print(f"[{name}] 固定参数 HDBSCAN mcs={mcs_use}, ARI={best_ari_hdb:.4f}")
                if best_ari_hdb > best_ari_db:
                    best_params[name] = {'method': 'hdbscan', 'param': mcs_use}
                    print(f"[{name}] => 选用 HDBSCAN (ARI 更高)")
                else:
                    best_params[name] = {'method': 'dbscan', 'param': eps_use}
                    print(f"[{name}] => 选用 DBSCAN (ARI 更高)")
            else:
                best_params[name] = {'method': 'dbscan', 'param': eps_use}
                print(f"[{name}] 未搜参，DBSCAN eps={eps_use}（未比较 HDBSCAN）")
            continue

        best_eps, best_ari_db = search_best_dbscan_eps(train_sim, true_labels)
        print(f"[{name}] DBSCAN  最优 eps={best_eps:.2f}, ARI={best_ari_db:.4f}")

        best_mcs, best_ari_hdb = search_best_hdbscan_mcs(train_sim, true_labels)
        if HAS_HDBSCAN:
            print(f"[{name}] HDBSCAN 最优 mcs={best_mcs}, ARI={best_ari_hdb:.4f}")

        if not AUTO_PICK_DBSCAN_OR_HDBSCAN:
            if FORCED_CLUSTER_METHOD == 'hdbscan':
                if not HAS_HDBSCAN:
                    best_params[name] = {'method': 'dbscan', 'param': best_eps}
                    print(f"[{name}] 强制 HDBSCAN 但未安装 => DBSCAN eps={best_eps}")
                else:
                    best_params[name] = {'method': 'hdbscan', 'param': best_mcs}
                    print(f"[{name}] => 强制 HDBSCAN mcs={best_mcs}")
            else:
                best_params[name] = {'method': 'dbscan', 'param': best_eps}
                print(f"[{name}] => 强制 DBSCAN eps={best_eps}")
        elif HAS_HDBSCAN and best_ari_hdb > best_ari_db:
            best_params[name] = {'method': 'hdbscan', 'param': best_mcs}
            print(f"[{name}] => 选用 HDBSCAN (ARI 更高)")
        else:
            best_params[name] = {'method': 'dbscan', 'param': best_eps}
            print(f"[{name}] => 选用 DBSCAN (ARI 更高)")

    # ---- 5. 测试集聚类 + 生成 submission ----
    print("\n========== 生成 submission.csv ==========")
    results = None

    for name in all_names:
        test_sim = compute_similarity(test_features[name])
        p = best_params[name]

        if p['method'] == 'hdbscan':
            clusters = run_HDBSCAN(test_sim, min_cluster_size=p['param'])
        else:
            clusters = run_DBSCAN(test_sim, eps=p['param'])

        # Fix 6: 用 dataset.df['image_id'] 而非 dataset.metadata['image_id']
        image_ids = test_datasets[name].df['image_id'].values

        result = pd.DataFrame({
            'image_id': image_ids,
            'cluster':  [f'cluster_{name}_{c}' for c in clusters],
        })
        results = pd.concat([results, result], ignore_index=True) if results is not None else result

        n_clusters = len(np.unique(clusters))
        print(f"  {name}: {len(clusters)} 张，{n_clusters} 个 cluster，"
              f"方法={p['method']}，参数={p['param']}")

    results.to_csv('submission.csv', index=False)
    print(f"\n完成！submission.csv 已保存，共 {len(results)} 行。")