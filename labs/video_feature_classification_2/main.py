# 实验二入口。
# 用帧级人脸关键点建立逻辑回归分类器，比较 136、161、236 维特征。
# 附加任务按片段训练 OMG 效价、唤醒度岭回归模型。
import argparse
from collections import Counter
from joblib import dump
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from tqdm import tqdm

from video_feature_classification_2.accuracy import Accuracy, CLIP_AGGREGATION
from video_feature_classification_2.feature_regression import fit_clip_regression
from course_scope import FEATURE_RESULTS, VIDEO_CLASSIFIER, VIDEO_FEATURE_SETS

from pytorch_5.common.datasets_parsers.av_parser import AVDBParser
from video_feature_classification_2.split_omg import split_omg


# 固定 Python 和 NumPy 的随机种子，让数据处理中的随机步骤可复现。
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


# 从清单读取带关键点的片段，默认每段最多取 50 帧，并保留片段边界与真实标签。
def get_data(dataset_root, file_list, max_num_clips=0, max_num_samples=50):
    dataset_parser = AVDBParser(
        str(dataset_root),
        str(file_list),
        max_num_clips=max_num_clips,
        max_num_samples=max_num_samples,
        ungroup=False,
        load_image=False,
    )
    data = dataset_parser.get_data()
    print(f"[{Path(file_list).name}] clips: {len(data)}, raw frames: {dataset_parser.get_dataset_size()}")
    return data


# 将单帧的 68 个坐标点对齐并展开为 136 维，再计算 25 项几何量。
# 眼间距过小的退化帧返回两个空值。
def extract_frame_geometry(lm):
    """
    提取尺度、平移、头部倾斜不变的 68 点面部几何特征
    返回: (aligned_coords_136, compact_geo_25)
    """
    lm = np.asarray(lm, dtype=np.float32)  # (68, 2)
    nose = lm[30]
    left_eye_c = lm[36:42].mean(axis=0)
    right_eye_c = lm[42:48].mean(axis=0)

    eye_vec = right_eye_c - left_eye_c
    eye_dist = np.linalg.norm(eye_vec)
    if eye_dist < 1e-3:
        return None, None

    # 1. 平移归一化 + 尺度归一化 + 头部水平旋转对齐
    norm_lm = (lm - nose) / eye_dist
    roll_angle = np.arctan2(eye_vec[1], eye_vec[0])
    c, s = np.cos(-roll_angle), np.sin(-roll_angle)
    rot_mat = np.array([[c, -s], [s, c]], dtype=np.float32)
    aligned = norm_lm @ rot_mat.T  # (68, 2)

    al_left_eye = aligned[36:42].mean(axis=0)
    al_right_eye = aligned[42:48].mean(axis=0)

    # 2. 紧凑几何特征（距离、比例、角度、对称性）
    face_w = np.linalg.norm(aligned[16] - aligned[0]) + 1e-6
    face_h = np.linalg.norm(aligned[8] - (aligned[19] + aligned[24]) / 2.0) + 1e-6

    # 嘴巴特征
    mouth_w = np.linalg.norm(aligned[54] - aligned[48]) + 1e-6
    mouth_h = np.linalg.norm(aligned[57] - aligned[51])
    mouth_inner_h = np.linalg.norm(aligned[66] - aligned[62])
    mouth_ratio = mouth_h / mouth_w
    mouth_inner_ratio = mouth_inner_h / mouth_w
    mouth_w_ratio = mouth_w / face_w
    mouth_center_y = (aligned[51, 1] + aligned[57, 1]) / 2.0
    left_corner_lift = mouth_center_y - aligned[48, 1]
    right_corner_lift = mouth_center_y - aligned[54, 1]

    # 眼睛特征 (EAR)
    l_eye_w = np.linalg.norm(aligned[39] - aligned[36]) + 1e-6
    l_eye_h = (np.linalg.norm(aligned[37] - aligned[41]) + np.linalg.norm(aligned[38] - aligned[40])) / 2.0
    r_eye_w = np.linalg.norm(aligned[45] - aligned[42]) + 1e-6
    r_eye_h = (np.linalg.norm(aligned[43] - aligned[47]) + np.linalg.norm(aligned[44] - aligned[46])) / 2.0
    l_ear = l_eye_h / l_eye_w
    r_ear = r_eye_h / r_eye_w

    # 眉毛特征
    l_brow_eye = np.linalg.norm(aligned[19] - al_left_eye)
    r_brow_eye = np.linalg.norm(aligned[24] - al_right_eye)
    l_brow_inner_h = al_left_eye[1] - aligned[21, 1]
    r_brow_inner_h = al_right_eye[1] - aligned[22, 1]
    brow_inner_dist = np.linalg.norm(aligned[22] - aligned[21])
    l_brow_angle = np.arctan2(aligned[21, 1] - aligned[17, 1], aligned[21, 0] - aligned[17, 0])
    r_brow_angle = np.arctan2(aligned[26, 1] - aligned[22, 1], aligned[26, 0] - aligned[22, 0])

    # 下巴与脸颊
    chin_dist = np.linalg.norm(aligned[8])
    mouth_to_chin = np.linalg.norm(aligned[8] - aligned[57]) / face_h
    nose_to_mouth = np.linalg.norm(aligned[51] - aligned[33]) / face_h

    # 左右对称性特征
    sym_ear = abs(l_ear - r_ear)
    sym_brow = abs(l_brow_eye - r_brow_eye)
    sym_mouth_lift = abs(left_corner_lift - right_corner_lift)

    # 特征顺序构成训练输入的一部分。
    # 最后一列显式保留原始双眼夹角，供模型利用对齐前的头部倾斜信息。
    compact = np.array(
        [
            mouth_w, mouth_h, mouth_inner_h, mouth_ratio, mouth_inner_ratio, mouth_w_ratio,
            left_corner_lift, right_corner_lift,
            l_ear, r_ear, (l_ear + r_ear) / 2.0,
            l_brow_eye, r_brow_eye, l_brow_inner_h, r_brow_inner_h,
            brow_inner_dist, l_brow_angle, r_brow_angle,
            chin_dist, mouth_to_chin, nose_to_mouth,
            sym_ear, sym_brow, sym_mouth_lift, roll_angle,
        ],
        dtype=np.float32,
    )
    return aligned.ravel(), compact


# 清理无效帧，然后按片段构造每帧 236 维向量。
# 会同步修订传入的片段列表与帧列表，保证评估阶段的片段长度和标签边界一致。
def calc_features(data):
    """
    为每个 clip 的每一帧构造：静态几何特征 + 片段内动态时序特征
    同步清理无效帧和空 clip，确保与 Accuracy 严格对齐
    """
    feat, targets = [], []
    valid_clips = []

    for clip in tqdm(data, desc="calc video features", unit="clip"):
        rm_list = []
        clip_coords = []
        clip_compacts = []
        clip_labels = []

        for sample in clip.data_samples:
            if sample.labels is None or sample.landmarks is None or len(sample.landmarks) != 68:
                rm_list.append(sample)
                continue
            coords, compact = extract_frame_geometry(sample.landmarks)
            if coords is None or not np.isfinite(coords).all() or not np.isfinite(compact).all():
                rm_list.append(sample)
                continue
            clip_coords.append(coords)
            clip_compacts.append(compact)
            clip_labels.append(int(sample.labels))

        # 特征列表、帧标签和片段长度必须同步剔除无效帧，否则片段投票会跨越边界。
        for sample in rm_list:
            clip.data_samples.remove(sample)

        if len(clip.data_samples) == 0:
            continue

        if clip.labels is None:
            clip.labels = Counter(clip_labels).most_common(1)[0][0]

        valid_clips.append(clip)
        clip_coords = np.asarray(clip_coords, dtype=np.float32)       # (T, 136)
        clip_compacts = np.asarray(clip_compacts, dtype=np.float32)   # (T, 25)

        # 片段内时序统计（只用当前 clip 自身，绝不跨样本泄漏）
        comp_mean = clip_compacts.mean(axis=0, keepdims=True)
        comp_std = clip_compacts.std(axis=0, keepdims=True)
        comp_diff_mean = clip_compacts - comp_mean

        # 相邻帧差分（捕捉微表情变化速度）
        comp_delta = np.zeros_like(clip_compacts)
        if len(clip_compacts) > 1:
            comp_delta[1:] = clip_compacts[1:] - clip_compacts[:-1]

        # 拼接每帧特征: 136 + 25 + 25 + 25 + 25 = 236 维
        T = len(clip_compacts)
        # 拼接坐标、紧凑几何、相对均值偏差、一阶差分以及重复到每帧的片段标准差。
        clip_feats = np.concatenate(
            [
                clip_coords,
                clip_compacts,
                comp_diff_mean,
                comp_delta,
                np.repeat(comp_std, T, axis=0),
            ],
            axis=1,
        )
        feat.append(clip_feats)
        targets.extend(clip_labels)

    data[:] = valid_clips
    feat = np.vstack(feat).astype(np.float32)
    targets = np.asarray(targets, dtype=np.int32)
    print(f"Valid clips: {len(data)}, feat shape: {feat.shape}, unique labels: {sorted(set(targets))}")
    return feat, targets



# 用评估器聚合帧预测，回填片段指标。
# 预测和汇总先写临时文件再替换，减少留下半写入结果的概率。
def save_clip_results(evaluator, predicted, prediction_path, result, summary_path):
    clips = evaluator.by_clips(predicted, prefix=VIDEO_CLASSIFIER)
    result["Clip_Acc"] = round(clips["acc"], 4)
    result["Clip_MacroF1"] = round(clips["macro_f1"], 4)
    result["Clip_WeightedF1"] = round(clips["weighted_f1"], 4)
    result["Clip_Aggregation"] = CLIP_AGGREGATION
    temporary = prediction_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, target=evaluator.target_all, prediction=predicted,
                        clip_target=evaluator.target_clips, clip_prediction=clips["prediction"])
    temporary.replace(prediction_path)
    temporary = summary_path.with_suffix(".tmp")
    result.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(summary_path)
    return clips


# 仅用训练集拟合中位数填补、标准化和类别均衡逻辑回归。
# 返回评估帧类别以及重新推理所需的三个已拟合对象。
def classification(train_features, train_labels, eval_features):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_features = scaler.fit_transform(imputer.fit_transform(train_features))
    eval_features = scaler.transform(imputer.transform(eval_features))
    # 同步打乱训练特征和标签行，保持一一对应。
    # 较少见的类别由 balanced 类别权重补偿。
    permutation = np.random.RandomState(42).permutation(len(train_labels))
    model = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", random_state=42)
    model.fit(train_features[permutation], train_labels[permutation])
    return model.predict(eval_features), {"model": model, "imputer": imputer, "scaler": scaler}


def read_features(root, file_list):
    clips = get_data(root, file_list)
    features, labels = calc_features(clips)
    return features, labels, clips


def clip_features(data):
    features, _, clips = data
    ends = np.cumsum([len(clip.data_samples) for clip in clips])
    rows = np.vstack([frames.mean(axis=0) for frames in np.split(features, ends[:-1])])
    return rows, clips


def evaluate(dataset, split, root, data, predictions, train_size, out):
    _, labels, clips = data
    ids = [Path(c.folder_rel_path).relative_to(root).as_posix() for c in clips]
    lengths = [len(c.data_samples) for c in clips]
    targets = [c.labels for c in clips]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "evaluation_labels.npz", clip_ids=ids, split=split,
                        test_clip_lengths=lengths, test_clip_labels=targets,
                        test_va=[[c.valence, c.arousal] for c in clips])
    details = {"clip": ids, "frames": lengths, "label": targets}
    comparison = out / "feature_comparison"
    rows = []
    for name, width in VIDEO_FEATURE_SETS.items():
        full = width == 236
        directory = out if full else comparison / name
        prefix = VIDEO_CLASSIFIER if full else name
        evaluator = Accuracy(labels, targets, lengths, experiment_name=dataset, save_dir=directory)
        prediction = predictions[name]
        frames = evaluator.by_frames(prediction, prefix=prefix)
        if full:
            result = pd.DataFrame([{
                "Dataset": dataset, "Split": split, "Model": VIDEO_CLASSIFIER,
                "Features": "Coordinates+Geometry+Temporal", "Training_Frames": train_size,
                "Evaluated_Frames": len(labels), "Evaluated_Clips": len(clips), "PCA": 0,
                "Frame_Acc": round(frames["acc"], 4), "Frame_MacroF1": round(frames["macro_f1"], 4),
            }])
            votes = save_clip_results(evaluator, prediction, out / f"{prefix}_predictions.npz",
                                      result, out / f"{dataset}_summary.csv")
        else:
            votes = evaluator.by_clips(prediction, prefix=prefix)
            np.savez_compressed(directory / "predictions.npz",
                                frame_prediction=prediction, clip_prediction=votes["prediction"])
        details[f"prediction_{width}"] = votes["prediction"]
        rows.append({"feature_set": name, "feature_count": width, "split": split,
                     "frame_macro_f1": frames["macro_f1"], "clip_macro_f1": votes["macro_f1"],
                     "frame_accuracy": frames["acc"], "clip_accuracy": votes["acc"],
                     "clip_weighted_f1": votes["weighted_f1"]})
    pd.DataFrame(details).to_csv(out / "clip_predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(comparison / "summary.csv", index=False)


def run_dataset(dataset, base, args):
    out = FEATURE_RESULTS[2] / dataset
    if dataset == "omg":
        folder = base / "OMGEmotionChallenge"
        root = folder / "frames"
        train, valid, test = split_omg(folder)
        files = {"validation": valid, "test": test}
    else:
        folder = base / "Ryerson"
        root = folder / "Video"
        train = folder / "train_data_with_landmarks(1).txt"
        files = {"test": folder / "test_data_with_landmarks(1).txt"}

    training = read_features(root, train)
    evaluation = {key: read_features(root, path) for key, path in files.items()}
    if not args.regression_only:
        # 同一模型对两个划分逐行预测。拼接仅用于推理，所有拟合步骤仅见训练集。
        features, labels, _ = training
        batches = [data[0] for data in evaluation.values()]
        boundaries = np.cumsum([len(batch) for batch in batches])[:-1]
        all_eval = np.vstack(batches)
        predictions = {split: {} for split in files}
        for name, width in VIDEO_FEATURE_SETS.items():
            pred, model = classification(features[:, :width], labels, all_eval[:, :width])
            directory = out if width == 236 else out / "feature_comparison" / name
            directory.mkdir(parents=True, exist_ok=True)
            dump(model, directory / "model.joblib", compress=3)
            for split, part in zip(files, np.split(pred, boundaries)):
                predictions[split][name] = part
        for split, data in evaluation.items():
            evaluate(dataset, split, root, data, predictions[split], len(labels),
                     out if split == "test" else out / split)

    if dataset == "omg" and not args.classification_only:
        fit_clip_regression(*clip_features(training), *clip_features(evaluation["validation"]),
                            root, out / "regression", test=clip_features(evaluation["test"]),
                            scaler=QuantileTransformer(n_quantiles=256, output_distribution="normal",
                                                       random_state=42))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 2: facial landmark emotion classification")
    parser.add_argument("--dataset", choices=["ryerson", "omg", "all"], default="all")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "my_work" / "task2" / "data")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--regression-only", action="store_true")
    mode.add_argument("--classification-only", action="store_true")
    args = parser.parse_args()
    if args.regression_only and args.dataset == "ryerson":
        parser.error("regression is available only for OMG")
    set_seed(42)
    datasets = ("ryerson", "omg")
    for name in datasets:
        if args.dataset in ("all", name) and (not args.regression_only or name == "omg"):
            run_dataset(name, args.data_root, args)
    if not args.regression_only:
        output = FEATURE_RESULTS[2]
        summaries = [output / name / f"{name}_summary.csv" for name in datasets]
        tables = [pd.read_csv(path) for path in summaries if path.is_file()]
        pd.concat(tables, ignore_index=True).query("Split == 'test'").to_csv(
            output / "task2_summary.csv", index=False, encoding="utf-8-sig")
