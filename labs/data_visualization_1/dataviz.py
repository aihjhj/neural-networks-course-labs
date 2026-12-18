# 实验一入口。
# 把 RAVDESS 的厌恶和惊讶片段转换为两组特征，用 PCA 和 PyTorch t-SNE 做二维可视化。
# 每个点对应一个片段，类别标签用于着色和评分。
import argparse
import csv
import random
import sys
from pathlib import Path

# 确保无论从项目根目录还是当前目录运行，都能正确导入模块
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(CURRENT_DIR))

from course_scope import FEATURE_RESULTS, VISUAL_FEATURES

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.preprocessing import StandardScaler

from t_sne.tsne import TSNE as torchTSNE, joint_probabilities
from t_sne.wrapper import Wrapper

try:
    from pytorch.common.datasets_parsers.av_parser import AVDBParser
except ImportError:
    from pytorch_5.common.datasets_parsers.av_parser import AVDBParser


# 同时固定 Python、NumPy 和 PyTorch 的随机种子。
# 检测到 CUDA 时也初始化 GPU 随机数生成器。
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 从标注文件按片段读取关键点和类别信息。
# 保持 `ungroup=False`，后续才能在同一片段内求均值。
# 此步骤只依赖标注。
def get_data(dataset_root, file_list, max_num_clips=0):
    dataset_parser = AVDBParser(
        str(dataset_root),
        str(file_list),
        max_num_clips=max_num_clips,
        ungroup=False,
        load_image=False,
    )
    data = dataset_parser.get_data()
    print("clips count:", len(data))
    print("frames count:", dataset_parser.get_dataset_size())
    return data


# 输入按 68 点规范排列的 `[68, 2]` 坐标，输出 16 个浮点几何描述量。
# 眼中心用于消除平移、大小和画面内转角的影响。
def extract_frame_features(lm):
    """提取单帧的旋转对齐、尺度归一化面部情绪几何特征（16 维）"""
    lm = np.asarray(lm, dtype=np.float32)  # shape: (68, 2)

    # 1. 以鼻尖(30)为原点，两眼中心连线做尺度归一化与平面旋正
    nose = lm[30]
    left_eye = lm[36:42].mean(axis=0)
    right_eye = lm[42:48].mean(axis=0)
    eye_vec = right_eye - left_eye
    eye_dist = np.linalg.norm(eye_vec) + 1e-6

    angle = np.arctan2(eye_vec[1], eye_vec[0])
    cos_a, sin_a = np.cos(-angle), np.sin(-angle)
    rot_mat = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    # 先减去鼻尖并除以眼间距，再右乘旋转矩阵的转置，让眼睛连线与水平方向对齐。
    norm_lm = ((lm - nose) / eye_dist) @ rot_mat.T

    left_eye_n = norm_lm[36:42].mean(axis=0)
    right_eye_n = norm_lm[42:48].mean(axis=0)

    # 2. 嘴巴特征（张嘴、抿嘴、嘴角升降、上唇抬起）
    mouth_w = np.linalg.norm(norm_lm[54] - norm_lm[48]) + 1e-6
    mouth_h = np.linalg.norm(norm_lm[57] - norm_lm[51])
    mouth_inner_h = np.linalg.norm(norm_lm[66] - norm_lm[62])
    mouth_ratio = mouth_h / mouth_w
    mouth_inner_ratio = mouth_inner_h / mouth_w
    mouth_center_y = (norm_lm[51, 1] + norm_lm[57, 1]) / 2.0
    mouth_corner_l_y = mouth_center_y - norm_lm[48, 1]
    mouth_corner_r_y = mouth_center_y - norm_lm[54, 1]
    upper_lip_to_nose = norm_lm[51, 1] - norm_lm[33, 1]
    jaw_drop = norm_lm[8, 1]

    # 3. 眼睛睁开度 (EAR)
    left_eye_w = np.linalg.norm(norm_lm[39] - norm_lm[36]) + 1e-6
    left_eye_h = (
        np.linalg.norm(norm_lm[37] - norm_lm[41])
        + np.linalg.norm(norm_lm[38] - norm_lm[40])
    ) / 2.0
    right_eye_w = np.linalg.norm(norm_lm[45] - norm_lm[42]) + 1e-6
    right_eye_h = (
        np.linalg.norm(norm_lm[43] - norm_lm[47])
        + np.linalg.norm(norm_lm[44] - norm_lm[46])
    ) / 2.0
    left_ear = left_eye_h / left_eye_w
    right_ear = right_eye_h / right_eye_w

    # 4. 眉毛高度与皱眉程度（图像坐标系 y 向下，eye_y - brow_y 越大表示眉越高）
    left_brow_h = left_eye_n[1] - norm_lm[17:22, 1].mean()
    right_brow_h = right_eye_n[1] - norm_lm[22:27, 1].mean()
    inner_brow_h = (
        (left_eye_n[1] + right_eye_n[1]) / 2.0
        - (norm_lm[21, 1] + norm_lm[22, 1]) / 2.0
    )
    brow_inner_dist = np.linalg.norm(norm_lm[22] - norm_lm[21])
    nose_wing_y = (norm_lm[31, 1] + norm_lm[35, 1]) / 2.0

    return np.array(
        [
            mouth_w,
            mouth_h,
            mouth_inner_h,
            mouth_ratio,
            mouth_inner_ratio,
            mouth_corner_l_y,
            mouth_corner_r_y,
            upper_lip_to_nose,
            jaw_drop,
            left_ear,
            right_ear,
            left_brow_h,
            right_brow_h,
            inner_brow_h,
            brow_inner_dist,
            nose_wing_y,
        ],
        dtype=np.float32,
    )


# 为每个有效片段生成原始坐标均值（136 维）和对齐几何均值（16 维）。
# 两组向量与同一标签数组逐行对应。
def calc_features(data):
    targets, raw_coords, geometry_means = [], [], []
    for clip in data:
        if len(clip.data_samples) == 0:
            continue
        # 讲义重点关注 RAVDESS 的 disgust(7) 和 surprised(8) 两类
        label = int(clip.labels) if clip.labels is not None else int(clip.data_samples[0].labels)
        if label not in [7, 8]:
            continue

        frame_feats, landmarks = [], []
        for sample in clip.data_samples:
            if sample.landmarks is None or len(sample.landmarks) != 68:
                continue
            f = extract_frame_features(sample.landmarks)
            if np.isnan(f).any() or np.isinf(f).any():
                continue
            frame_feats.append(f)
            landmarks.append(np.asarray(sample.landmarks, dtype=np.float32).ravel())

        # 每个片段至少保留三个有效帧。
        # 坐标和几何量来自同一批帧，可公平比较两种表示。
        if len(frame_feats) < 3:
            continue

        frame_feats = np.asarray(frame_feats, dtype=np.float32)  # (T, 16)
        targets.append(label)
        raw_coords.append(np.mean(landmarks, axis=0))
        geometry_means.append(frame_feats.mean(axis=0))

    return {
        "raw_coordinate_mean": np.asarray(raw_coords, dtype=np.float32),
        "aligned_geometry_mean": np.asarray(geometry_means, dtype=np.float32),
    }, np.asarray(targets, dtype=np.int32)


# 按真实类别给二维坐标着色。
# 投影的横纵轴没有固定物理意义，因此隐藏刻度并保存散点图。
def plot_single(points2D, targets, title, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    label_map = {7: ("Disgust (7)", "#1f77b4"), 8: ("Surprised (8)", "#ff7f0e")}
    for lbl, (name, color) in label_map.items():
        mask = targets == lbl
        ax.scatter(points2D[mask, 0], points2D[mask, 1], c=color, label=name, s=24, alpha=0.8)
    ax.set_title(title)
    ax.legend()
    ax.set_xticks([])
    ax.set_yticks([])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# 横轴按实际优化轮次计数，纵轴使用每次前向计算得到的 KL 损失，便于观察训练是否趋稳。
def plot_loss_curve(loss_history, save_path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(loss_history) + 1), loss_history, color="#2ca02c", linewidth=1.8)
    ax.set_title("PyTorch t-SNE KL Divergence Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("KL Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# 在相同片段上比较标准化特征空间、二维 PCA 和二维 t-SNE 的轮廓系数。
# 保存嵌入、训练曲线和复算所需数据。
def run_comparison(feat, targets, out_dir, pca_dim=50, tsne_dim=2, seed=42, epochs=1000):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 保存特征矩阵与标签，方便复现与报告分析
    np.save(out_dir / "feature_matrix.npy", feat)
    np.save(out_dir / "feature_targets.npy", targets)

    # 统一标准化
    feat_scaled = StandardScaler().fit_transform(feat)
    n_samples = feat_scaled.shape[0]
    perplexity = min(30.0, max(1.0, (n_samples - 1) / 3.0))

    # 1. 基线 A：直接 PCA 降到 2 维
    pca_2d = PCA(n_components=2, random_state=seed).fit_transform(feat_scaled)
    sil_pca = silhouette_score(pca_2d, targets)
    plot_single(pca_2d, targets, f"PCA 2D (Silhouette={sil_pca:.3f})", out_dir / "pca_2d.png")

    # 先用 PCA 降维去噪，提升 t-SNE 稳定性
    # t-SNE 先以 PCA 提炼高维输入，预投影上限同时受配置、输入列数和样本数限制。
    # 二维 PCA 对照在前面单独拟合。
    use_pca_dim = min(pca_dim, feat_scaled.shape[1], n_samples - 1)
    feat_pca = (
        PCA(n_components=use_pca_dim, random_state=seed).fit_transform(feat_scaled)
        if use_pca_dim > 0
        else feat_scaled
    )

    # 用欧氏距离平方计算高维邻居概率。
    # 困惑度大致表示每个点期待拥有的有效邻居数。
    distances2 = pairwise_distances(feat_pca, metric="euclidean", squared=True).astype(np.float32)
    pij = joint_probabilities(distances2, perplexity)

    i, j = np.indices(pij.shape)
    i, j = i.ravel(), j.ravel()
    pij = pij.ravel().astype("float32")
    # 去掉自身与自身的配对，保留两个方向的异点对。
    # 320 个点对应 320×319 个有序对。
    idx = i != j
    i, j, pij = i[idx], j[idx], pij[idx]

    model = torchTSNE(n_points=n_samples, n_dim=tsne_dim)
    w = Wrapper(model, cuda=True, batchsize=len(pij), epochs=epochs, lr=0.1)
    print(f"\n--- Start training PyTorch t-SNE (samples={n_samples}, pairs={len(pij)}, perplexity={perplexity:.1f}) ---")
    loss_history = w.fit(pij, i, j)
    plot_loss_curve(loss_history, out_dir / "tsne_loss_curve.png")
    with (out_dir / "tsne_loss_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "kl_divergence"])
        writer.writerows(enumerate(loss_history, start=1))

    # Embedding 的权重就是低维坐标。
    # 脱离梯度图后移到 CPU，转成 NumPy 供绘图与存档。
    embed_torch = model.logits.weight.detach().cpu().numpy()
    np.savez_compressed(out_dir / "embeddings.npz", labels=targets, pca=pca_2d,
                        torch_tsne=embed_torch)
    sil_torch = silhouette_score(embed_torch, targets)
    plot_single(embed_torch, targets, f"PyTorch t-SNE (Silhouette={sil_torch:.3f})", out_dir / "tsne_torch.png")

    plot_comparison(pca_2d, embed_torch, targets, sil_pca, sil_torch, out_dir)
    return {
        "Clips": n_samples,
        "FeatureCount": feat.shape[1],
        "Perplexity": perplexity,
        "Epochs": epochs,
        "FinalKL": loss_history[-1],
        "FeatureSpace": silhouette_score(feat_scaled, targets),
        "PCA": sil_pca,
        "PyTorch_tSNE": sil_torch,
    }


# 把 PCA 与 t-SNE 放在同一张图中，复用类别配色，标题显示各自的轮廓系数。
def plot_comparison(pca_2d, embed_torch, targets, sil_pca, sil_torch, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    results = [
        (pca_2d, f"PCA 2D\nSilhouette={sil_pca:.3f}"),
        (embed_torch, f"PyTorch t-SNE\nSilhouette={sil_torch:.3f}"),
    ]
    label_map = {7: ("Disgust (7)", "#1f77b4"), 8: ("Surprised (8)", "#ff7f0e")}
    for ax, (pts, title) in zip(axes, results):
        for lbl, (name, color) in label_map.items():
            mask = targets == lbl
            ax.scatter(pts[mask, 0], pts[mask, 1], c=color, label=name, s=18, alpha=0.8)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(out_dir / "tsne_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)



# 仅在图、矩阵、标签及训练记录齐全且轮次匹配时返回已有汇总行，否则由入口重新计算。
def reuse_comparison(output, epochs):
    summary = output.parent / "feature_comparison.csv"
    files = ("embeddings.npz", "feature_matrix.npy", "feature_targets.npy", "pca_2d.png",
             "tsne_torch.png", "tsne_loss_curve.png", "tsne_loss_history.csv", "tsne_comparison.png")
    if not summary.is_file() or not all((output / name).is_file() for name in files):
        return None
    with summary.open(encoding="utf-8-sig", newline="") as handle:
        return next((row for row in csv.DictReader(handle)
                     if row["Features"] == output.name and int(row["Epochs"]) == epochs), None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 1: compare PCA and PyTorch t-SNE")
    parser.add_argument("--epochs", type=int, default=1000)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    out_dir = FEATURE_RESULTS[1]
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = PROJECT_ROOT / "my_work" / "data" / "Ryerson"

    rows = []
    features = None
    # 优先使用已保存的正式实验结果。
    # 首次需要重算时只读取、处理一遍原始标注。
    for name in VISUAL_FEATURES:
        output = out_dir / name
        row = reuse_comparison(output, args.epochs)
        if row is None:
            if features is None:
                clips = get_data(data_root / "Video", data_root / "train_data_with_landmarks(1).txt")
                features, targets = calc_features(clips)
            set_seed(42)
            row = {"Features": name, **run_comparison(features[name], targets, output, epochs=args.epochs)}
        else:
            print(f"Reused {name} at {args.epochs} epochs", flush=True)
        rows.append(row)
    with (out_dir / "feature_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
