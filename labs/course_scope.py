# 集中定义六个实验的正式变体、配置名称和结果目录，使运行脚本与独立核验使用同一套记录规则。
"""Required course variants and their result locations."""

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REQUIRED = RESULTS / "required"
TASK4_RESNET_REPORT = REQUIRED / "task4_resnet18"
TASK4_RESNET_BASELINE = "Task4_ResNet18_NoAug_cuda0"
TASK4_RESNET_MIRROR = "Task4_Exp4_ResNet18_Pretrained_cuda0"
# 定义实验一两套特征、实验二三组输入维数、实验三两套声学配置，以及实验五两个采样步长。
VISUAL_FEATURES = ("raw_coordinate_mean", "aligned_geometry_mean")
VIDEO_CLASSIFIER = "LogReg_noPCA"
VIDEO_FEATURE_SETS = {
    "coordinates": 136,
    "coordinates_geometry": 161,
    "coordinates_geometry_temporal": 236,
}
AUDIO_FEATURES = ("IS09_emotion", "eGeMAPSv01a")
TASK5_STRIDES = (1, 3)
FEATURE_RESULTS = {
    1: RESULTS / "task1_visualization",
    2: RESULTS / "task2_video_features",
    3: RESULTS / "task3_audio_features",
}
# 用于把正式组名称映射到保存路径与实际运行前缀，防止汇总时纳入调试运行。
# The historical 30-epoch STPNet is checked as a reference only.
TASK6_CNN = RESULTS / "task6_audio_cnn"
TASK6_ENTRY = ROOT / "pytorch/AEmotionNet"
DEEP_GROUPS = {
    4: ("resnet18_noaug", "resnet18_mirror"),
    5: ("exp2_3d_d5_s1", "exp3_3d_d5_s3"),
    6: ("Task6_Exp5_Mask_MeanVar_MSE",),
}
DEEP_RUN_PREFIXES = {
    4: (TASK4_RESNET_BASELINE.removesuffix("_cuda0"), TASK4_RESNET_MIRROR.removesuffix("_cuda0")),
    5: ("Task5_Exp2_3D_d5_s1", "Task5_Exp3_3D_d5_s3"),
    6: DEEP_GROUPS[6],
}
DEEP_FOLDERS = {
    4: RESULTS / "task4_resnet18",
    5: RESULTS / "task5_cnn_3d",
    6: RESULTS / "task6_audio_stpnet",
}
DEEP_SUMMARIES = {4: TASK4_RESNET_REPORT, 5: DEEP_FOLDERS[5], 6: REQUIRED / "task6_stpnet_reference"}


# 返回无增强与水平翻转两次 ResNet18 运行的快照目录和对应保存配置。
def task4_resnet_pair():
    active = RESULTS / "task4_resnet18"
    return {
        "resnet18_noaug": (active / "snapshots" / TASK4_RESNET_BASELINE,
                           active / TASK4_RESNET_BASELINE / "config.yml"),
        "resnet18_mirror": (active / "snapshots" / TASK4_RESNET_MIRROR,
                            active / TASK4_RESNET_MIRROR / "config.yml"),
    }


# 按各任务正式组的名称前缀扫描快照目录，仅接受名称中设备后缀为 CPU 或 CUDA 加编号的运行。
def required_snapshots(task):
    snapshots = DEEP_FOLDERS[task] / "snapshots"
    for prefix in DEEP_RUN_PREFIXES[task]:
        for path in sorted(snapshots.glob(f"{prefix}_*")):
            device = path.name.removeprefix(f"{prefix}_")
            if path.is_dir() and (device == "cpu" or device.startswith("cuda") and device[4:].isdigit()):
                yield path


# 要求存在最佳模型且训练、验证历史都恰好覆盖第 1 至 30 轮，验证该次运行是否完整。
def completed_epochs(snapshot, name):
    if not (snapshot / f"{name}_best.model").is_file():
        return False
    for csv_name in ("epoch_history.csv", "val_history.csv"):
        path = snapshot / csv_name
        if not path.is_file():
            return False
        with path.open(encoding="utf-8-sig", newline="") as handle:
            if [row["epoch"] for row in csv.DictReader(handle)] != [str(i) for i in range(1, 31)]:
                return False
    return True


# 检查最佳权重的验证指标 JSON 和逐条预测 CSV 是否同时存在。
def has_validation_predictions(snapshot, name):
    return all((snapshot / f"{name}_best_validation_{suffix}").is_file()
               for suffix in ("metrics.json", "predictions.csv"))
