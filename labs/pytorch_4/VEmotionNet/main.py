# 实验四入口。
# 以同一 ResNet18 单帧回归配置比较无增强与水平翻转，支持训练、验证、测试以及 CCC 目标的快速检查。
import argparse
import csv
import json
import logging
import os
import pprint
import random
import sys
from pathlib import Path
from shutil import copyfile
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.optim as optim
import yaml

import pytorch_4 as _pytorch_4

sys.modules["pytorch"] = _pytorch_4

from accuracy import Accuracy, Accuracy3D
from models.pretrained_net import CNNNet
from pytorch_4.common.batcher.batch_processor import BatchProcessor4D
from pytorch_4.common.datasets_parsers.av_parser import AVDBParser
from pytorch_4.common.group_random_sampler import GroupRandomSampler
from pytorch_4.common.image_processor import TorchImageProcessor
from pytorch_4.common.images_batcher import ImagesBatcher
from pytorch_4.common.logging.logging_control import create_logger
from pytorch_4.common.losses import TotalLoss
from pytorch_4.common.lr_schedulers import SGDR_scheduler
from pytorch_4.common.net_trainer import NetTrainer


# 将数据、权重或输出的相对路径转到项目根目录。
# 空路径用于表示没有指定初始权重。
def _resolve_path(path_str: str) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return str(p)


# 配置为 local 或 server 等主机映射时取对应子项，否则直接使用原值。
def _extract_host_section(section, host):
    if isinstance(section, dict) and host in section:
        return section[host]
    return section


# 按项目根目录、调用路径和历史 `pytorch` 别名找配置。
# 找不到时列出尝试过的完整路径。
def _resolve_config_path(config_path: str) -> Path:
    requested = Path(config_path)
    candidates = [requested]
    if not requested.is_absolute():
        candidates.insert(0, PROJECT_ROOT / requested)

    if requested.parts and requested.parts[0] == "pytorch":
        alias_path = Path("pytorch_4", *requested.parts[1:])
        candidates.append(PROJECT_ROOT / alias_path)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    tried = "\n".join(f"  - {candidate}" for candidate in candidates)
    raise FileNotFoundError(f"Config file not found. Tried:\n{tried}")


# 安全读取 YAML，把模型与训练参数、数据划分、日志路径和初始权重分别整理，同时保留原始配置用于存档。
def load_config(config_path: str, host: str):
    cfg_path = _resolve_config_path(config_path)
    with open(cfg_path, encoding="utf-8") as yml_file:
        cfg = yaml.safe_load(yml_file)

    params = {
        key: cfg[key]
        for key in cfg
        if key not in ["dataset", "ini_net", "logging", "test"]
    }
    dataset = {}
    for split, val in cfg["dataset"].items():
        sub = _extract_host_section(val, host)
        dataset[split] = {
            "data_root": _resolve_path(sub["data_root"]),
            "file_list": _resolve_path(sub["file_list"]),
        }

    log = {}
    for key, val in cfg["logging"].items():
        log[key] = _resolve_path(_extract_host_section(val, host))

    ini_net = _resolve_path(_extract_host_section(cfg.get("ini_net", ""), host))
    return cfg, params, dataset, log, ini_net, str(cfg_path)


# 初始化 Python、NumPy、Torch 及可用的 CUDA 随机源，统一采样、增强和网络初始化的起点。
def _set_seed(seed: int, use_cuda: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)


# 逐一关闭批处理器，释放后台工作者和队列，正常完成和异常退出都调用。
def _cleanup_batchers(*batchers):
    for batcher in batchers:
        batcher.close()


# 用与训练一致的基础尺寸、色彩和归一化设置建立评估处理器，关闭随机增强。
def _build_valid_image_processor(params):
    aug_cfg = params["preproc"]["aug"]
    return TorchImageProcessor(
        image_size=[
            params["preproc"]["data_frame"]["width"],
            params["preproc"]["data_frame"]["height"],
        ],
        is_color=params["preproc"]["is_color"],
        mean=params["preproc"]["mean"],
        scale=params["preproc"]["scale"],
        crop_size=params["preproc"]["crop_size"],
        pad=aug_cfg["pad"],
        color=aug_cfg.get("color", "RGB"),
        use_cutout=False,
        use_mirroring=False,
        use_center_crop=aug_cfg["pad"] > 0
        or params["preproc"]["crop_size"] != params["preproc"]["data_frame"]["width"]
        or params["preproc"]["crop_size"] != params["preproc"]["data_frame"]["height"],
        use_random_gray=False,
    )


# 把 YAML 转成数据读取器、采样器、ResNet18、损失、优化器和调度器，交由通用训练器执行各轮训练与验证。
def train(args):
    cfg, params, dataset, log, ini_net, resolved_cfg_path = load_config(
        args.config, args.host
    )

    # 新检查点显式记录两个输出列的语义顺序，便于兼容旧 OMG 检查点。
    cfg["target_order"] = "valence_arousal"

    # 调试模式缩小数据量并只跑少量更新，用于验证程序链路。
    if args.debug:
        params["parser"]["max_num_clips"] = 10
        params["parser"]["max_num_samples"] = 10
        params["sampler"]["windows_per_clip"] = 1
        params["train_batcher"]["batch"] = 8
        params["valid_batcher"]["batch"] = 8
        params["train"]["epochs"] = 1
        params["train"]["steps_per_epoch"] = 2
        params["train"]["validate_every_epochs"] = 1
        params["train"]["snapshot_every_epochs"] = 0
        params["train"]["early_stopping_patience"] = 0
        params["train"]["step_print"] = 5
        params["train"]["experiment_name"] += "_debug"

    use_cuda = torch.cuda.is_available() and params["train"]["cuda_device"] != -1
    cuda_id = params["train"]["cuda_device"] if use_cuda else -1
    device = torch.device(f"cuda:{cuda_id}" if use_cuda else "cpu")
    device_tag = f"cuda{cuda_id}" if use_cuda else "cpu"

    experiment_name = f"{params['train']['experiment_name']}_{device_tag}"
    create_logger(
        log["log_dir"],
        experiment_name + ".log",
        console_level=logging.CRITICAL,
        file_level=logging.NOTSET,
    )

    pp = pprint.PrettyPrinter(indent=4)
    logging.info("Device: %s | Configuration:\n%s", device, pp.pformat(cfg))
    experiment_path = os.path.join(log["log_dir"], experiment_name)
    os.makedirs(experiment_path, exist_ok=True)
    # 快照目录之外也保存原配置，供答辩核对每一次运行的具体设置。
    copyfile(resolved_cfg_path, os.path.join(experiment_path, "config.yml"))

    _set_seed(params["seed"], use_cuda)

    # 训练和验证分别建解析器。
    # 采样、批大小和输出数都从当前配置读取。
    train_dataset_parser = AVDBParser(
        dataset_root=dataset["train"]["data_root"],
        file_list=dataset["train"]["file_list"],
        max_num_clips=params["parser"]["max_num_clips"],
        max_num_samples=params["parser"]["max_num_samples"],
        ungroup=params["preproc"]["data_frame"]["depth"] == 1,
        normalize="AFEW-VA" in dataset["train"]["data_root"],
        load_landmarks=False,
    )
    valid_dataset_parser = AVDBParser(
        dataset_root=dataset["valid"]["data_root"],
        file_list=dataset["valid"]["file_list"],
        max_num_clips=params["parser"]["max_num_clips"],
        max_num_samples=params["parser"]["max_num_samples"],
        ungroup=params["preproc"]["data_frame"]["depth"] == 1,
        normalize="AFEW-VA" in dataset["valid"]["data_root"],
        load_landmarks=False,
    )

    softmax_size = (
        params["net"]["softmax_size"]
        if params["net"]["softmax_size"] > 0
        else train_dataset_parser.get_class_num()
    )
    print(
        f"Device={device} | Train samples={len(train_dataset_parser.get_data())} | "
        f"Valid samples={len(valid_dataset_parser.get_data())} | Output dim={softmax_size}"
    )

    # 训练根据配置选帧。
    # 验证关闭打乱、随机采样与轮转，保证重复评估时顺序稳定。
    train_data_sampler = GroupRandomSampler(
        data=train_dataset_parser.get_data(),
        num_sample_per_classes=params["preproc"]["data_frame"]["depth"],
        samples_is_randomize=params["sampler"]["samples_is_randomize"],
        step_size_for_samples=params["sampler"]["step_size_for_samples"],
        windows_per_clip=params["sampler"].get("windows_per_clip", 1),
    )
    valid_data_sampler = GroupRandomSampler(
        data=valid_dataset_parser.get_data(),
        num_sample_per_classes=params["preproc"]["data_frame"]["depth"],
        samples_is_randomize=False,
        step_size_for_samples=params["sampler"]["step_size_for_samples"],
        is_shuffle=False,
        rotate_windows=False,
        windows_per_clip=params["sampler"].get("windows_per_clip", 1),
    )

    aug_cfg = params["preproc"]["aug"]
    # 图像训练处理器读取裁剪、翻转等增强选项。
    # 无增强与翻转组使用相同的基础归一化。
    train_image_processor = TorchImageProcessor(
        image_size=[
            params["preproc"]["data_frame"]["width"],
            params["preproc"]["data_frame"]["height"],
        ],
        is_color=params["preproc"]["is_color"],
        mean=params["preproc"]["mean"],
        scale=params["preproc"]["scale"],
        crop_size=params["preproc"]["crop_size"],
        pad=aug_cfg["pad"],
        color=aug_cfg.get("color", "RGB"),
        use_cutout=aug_cfg["use_cutout"],
        use_mirroring=aug_cfg["use_mirroring"],
        use_center_crop=aug_cfg["use_center_crop"],
        use_random_gray=aug_cfg.get("use_random_gray", False),
    )
    valid_image_processor = _build_valid_image_processor(params)

    # 验证集必须保持 disk_reader_process_num=1，确保输出顺序与 valid_data 完全对齐
    # 批加载器分别预取训练和验证样本，验证只遍历一轮，由训练器按需要重新触发。
    train_images_batcher = ImagesBatcher(
        queue_size=params["train_batcher"]["queue_size"],
        batch_size=params["train_batcher"]["batch"],
        data_sampler=train_data_sampler,
        image_processor=train_image_processor,
        single_epoch=False,
        cache_data=False,
        disk_reader_process_num=params["train_batcher"]["disk_reader_process_num"],
    )
    valid_images_batcher = ImagesBatcher(
        queue_size=params["valid_batcher"]["queue_size"],
        batch_size=params["valid_batcher"]["batch"],
        data_sampler=valid_data_sampler,
        image_processor=valid_image_processor,
        single_epoch=True,
        cache_data=False,
        disk_reader_process_num=1,
    )

    # 转换为供网络使用的张量。
    # 单帧深度为 1 时每个输入直接对应一张图像。
    batch_processor = BatchProcessor4D(
        depth=params["preproc"]["data_frame"]["depth"],
        use_pin_memory=params["batch_proc"]["use_pin_memory"],
        cuda_id=cuda_id,
        use_async=params["batch_proc"]["use_async"],
    )

    # 配置中的 softmax_size 沿用旧字段名。
    # 对本回归任务表示效价、唤醒度两个输出，回归头不做 softmax。
    net_type = params["net"]["type"]
    net = CNNNet(
        num_classes=softmax_size,
        depth=params["net"]["depth"],
        data_size=params["preproc"]["data_frame"],
        net_type=net_type,
        use_pretrained=params["net"].get("pretrained", False),
    )

    loss = TotalLoss(params["losses"], 1, cuda_id)
    net.to(device)
    loss.to(device)

    # 仅在打开旧权重微调开关且路径可用时从指定文件加载网络状态。
    if params["net"]["fine_tune"] and ini_net and os.path.isfile(ini_net):
        cp = torch.load(ini_net, map_location=device, weights_only=False)
        state = (
            cp["model_state_dict"]
            if isinstance(cp, dict) and "model_state_dict" in cp
            else cp
        )
        net.load_state_dict(state)

    lr = float(params["opt"]["lr"])
    momentum = float(params["opt"]["momentum"])
    weight_decay = float(params["opt"]["weight_decay"])
    opt_type = params["opt"]["type"]

    # 把学习率、权重衰减等参数传给配置选中的优化器，正式 ResNet18 两组使用 Adam。
    if opt_type == "SGD":
        optimizer = optim.SGD(
            net.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=True,
        )
    elif opt_type == "Adam":
        optimizer = optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_type == "RMSprop":
        optimizer = optim.RMSprop(
            net.parameters(), lr=lr, weight_decay=weight_decay, momentum=momentum
        )
    else:
        raise ValueError(f"Unsupported optimizer: {opt_type}")

    # 学习率调度器按配置选取。
    # 正式配置在指定轮次按 gamma 缩减学习率。
    lr_scheduler_type = params["lr_scheduler"]["type"]
    gamma = float(params["lr_scheduler"]["gamma"])
    if lr_scheduler_type == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=gamma)
    elif lr_scheduler_type == "MultiStepLR":
        milestones = params["lr_scheduler"].get("milestones", [2, 3])
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=gamma
        )
    elif lr_scheduler_type == "ExponentialLR":
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    elif lr_scheduler_type == "SGDR":
        epoch_count = max(1, int(params["train"].get("epochs", 1)))
        scheduler = SGDR_scheduler(
            optimizer,
            lr_start=lr,
            lr_end=gamma * lr,
            lr_period=epoch_count,
            scale_lr=params["lr_scheduler"]["scale_lr"],
            scale_lr_fc=params["lr_scheduler"]["scale_lr_fc"],
        )
    else:
        raise ValueError(f"Unsupported scheduler: {lr_scheduler_type}")

    net_trainer = NetTrainer(
        logs_dir=log["tb_log_dir"],
        cuda_id=cuda_id,
        experiment_name=experiment_name,
        snapshot_dir=log["snapshot_dir"],
        config_data=cfg,
    )

    # 根据输入深度挑选帧级或窗口级评价，让验证时使用匹配的片段聚合规则。
    if params["preproc"]["data_frame"]["depth"] == 1:
        accuracy_fn = Accuracy(valid_dataset_parser.get_data())
    else:
        accuracy_fn = Accuracy3D(
            valid_dataset_parser.get_data(),
            depth=params["preproc"]["data_frame"]["depth"],
        )

    num_threads = min(8, os.cpu_count() or 4)
    torch.set_num_threads(num_threads)

    try:
        net_trainer.train(
            model=net,
            optimizer=optimizer,
            scheduler=scheduler,
            train_data_batcher=train_images_batcher,
            val_data_batcher=valid_images_batcher,
            batch_processor=batch_processor,
            loss_function=loss,
            epochs=params["train"]["epochs"],
            steps_per_epoch=params["train"].get("steps_per_epoch", 0),
            validate_every_epochs=params["train"].get("validate_every_epochs", 1),
            snapshot_every_epochs=params["train"].get("snapshot_every_epochs", 0),
            early_stopping_patience=params["train"].get(
                "early_stopping_patience", 0
            ),
            step_print=params["train"]["step_print"],
            accuracy_function=accuracy_fn,
        )
    finally:
        _cleanup_batchers(train_images_batcher, valid_images_batcher)
        sys.stdout.flush()
        sys.stderr.flush()
        logging.shutdown()


# 从指定权重构建网络，在选定划分上无梯度推理。
# 恢复旧权重的列顺序，导出对应帧或窗口的预测与汇总指标。
def test(args):
    cfg, params, dataset, log, _, _ = load_config(args.config, args.host)
    test_cfg = cfg["test"]
    split = args.split
    # 选择课程验证清单，或显式指定的独立测试清单。
    # 检查两者不会误用同一路径。
    if split == "validation":
        test_data_root = dataset["valid"]["data_root"]
        test_file_list = dataset["valid"]["file_list"]
    else:
        test_ds = _extract_host_section(test_cfg["dataset"], args.host)
        test_data_root = _resolve_path(test_ds["data_root"])
        test_file_list = _resolve_path(test_ds["test_file_list"])
        if Path(test_file_list).resolve() == Path(dataset["valid"]["file_list"]).resolve():
            raise ValueError("A test split must use a separate file list")
    model_path = _resolve_path(args.model or test_cfg["file_model"])

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"测试模型文件不存在: {model_path}")

    use_cuda = torch.cuda.is_available() and test_cfg.get("cuda_device", -1) != -1
    cuda_id = test_cfg["cuda_device"] if use_cuda else -1
    device = torch.device(f"cuda:{cuda_id}" if use_cuda else "cpu")

    create_logger(
        log["log_dir"],
        f"test_{Path(model_path).stem}.log",
        console_level=logging.INFO,
        file_level=logging.NOTSET,
    )

    cp = torch.load(model_path, map_location=device, weights_only=False)
    # 优先使用 checkpoint 中保存的配置构建模型，确保结构与预处理一致
    ckpt_cfg = cp.get("config_data") if isinstance(cp, dict) else None
    eval_params = (
        {
            k: ckpt_cfg[k]
            for k in ckpt_cfg
            if k not in ["dataset", "ini_net", "logging", "test"]
        }
        if isinstance(ckpt_cfg, dict)
        else params
    )
    # 旧 OMG 模型没有当前列顺序标记，推理时需要在计算损失与指标前翻转输出两列。
    legacy_target_order = (
        "OMGEmotionChallenge" in test_data_root
        and (ckpt_cfg or {}).get("target_order") != "valence_arousal"
    )
    if args.debug:
        eval_params["parser"]["max_num_samples"] = 10
        eval_params["sampler"]["windows_per_clip"] = 1
        eval_params["valid_batcher"]["batch"] = 8

    depth = eval_params["preproc"]["data_frame"]["depth"]
    test_dataset_parser = AVDBParser(
        dataset_root=test_data_root,
        file_list=test_file_list,
        max_num_clips=0 if not args.debug else 10,
        max_num_samples=eval_params["parser"]["max_num_samples"],
        ungroup=depth == 1,
        normalize="AFEW-VA" in test_data_root,
        load_landmarks=False,
    )

    test_data_sampler = GroupRandomSampler(
        data=test_dataset_parser.get_data(),
        num_sample_per_classes=depth,
        samples_is_randomize=False,
        step_size_for_samples=eval_params["sampler"]["step_size_for_samples"],
        is_shuffle=False,
        rotate_windows=False,
        windows_per_clip=eval_params["sampler"].get("windows_per_clip", 1),
    )
    test_image_processor = _build_valid_image_processor(eval_params)
    test_images_batcher = ImagesBatcher(
        queue_size=eval_params["valid_batcher"]["queue_size"],
        batch_size=eval_params["valid_batcher"]["batch"],
        data_sampler=test_data_sampler,
        image_processor=test_image_processor,
        single_epoch=True,
        cache_data=False,
        disk_reader_process_num=1,
    )
    batch_processor = BatchProcessor4D(
        depth=depth,
        use_pin_memory=eval_params["batch_proc"]["use_pin_memory"],
        cuda_id=cuda_id,
        use_async=eval_params["batch_proc"]["use_async"],
    )

    # 优先按对应配置重新构建结构并加载状态字典，同时兼容旧的整模型对象。
    if isinstance(cp, dict) and "model_state_dict" in cp:
        net = CNNNet(
            num_classes=eval_params["net"]["softmax_size"],
            depth=eval_params["net"]["depth"],
            data_size=eval_params["preproc"]["data_frame"],
            net_type=eval_params["net"]["type"],
            use_pretrained=False,
        )
        net.load_state_dict(cp["model_state_dict"])
    elif isinstance(cp, dict) and "model" in cp:
        net = cp["model"]
    else:
        raise RuntimeError(f"无法从 {model_path} 中解析模型权重")

    net.to(device)
    net.eval()

    loss_fn = TotalLoss(eval_params["losses"], 1, cuda_id).to(device)
    accuracy_fn = (
        Accuracy(test_dataset_parser.get_data())
        if depth == 1
        else Accuracy3D(test_dataset_parser.get_data(), depth=depth)
    )

    targets_list, predict_list, clip_ids = [], [], []
    loss_weighted_sum, total_samples = 0.0, 0

    try:
        test_images_batcher.start()
        # 去掉梯度记录，跟踪各预测所属片段。
        # 最后根据样本数求损失的加权平均。
        with torch.no_grad():
            while True:
                batch = test_images_batcher.next_batch()
                if batch is None:
                    break
                if depth == 1:
                    batch_clip_ids = [sample.idx for sample in batch.data_samples]
                else:
                    num_groups = len(batch.data_samples) // depth
                    batch_clip_ids = [
                        batch.data_samples[i * depth].idx for i in range(num_groups)
                    ]
                data, target = batch_processor.pre_processing(batch)
                logits = net(data)
                if legacy_target_order:
                    logits = logits.flip(dims=(-1,))
                loss_val = loss_fn(logits, target)

                batch_n = int(target.shape[0])
                loss_weighted_sum += float(loss_val.item()) * batch_n
                total_samples += batch_n
                targets_list.append(target.detach().cpu().numpy())
                predict_list.append(logits.detach().cpu().numpy())
                clip_ids.extend(batch_clip_ids[:batch_n])
    finally:
        _cleanup_batchers(test_images_batcher)

    if total_samples == 0:
        raise RuntimeError("测试集未返回任何样本，请检查 test_file_list 与路径配置。")

    targets = np.concatenate(targets_list, axis=0)
    predict = np.concatenate(predict_list, axis=0)
    mean_loss = loss_weighted_sum / total_samples
    accuracy_fn(targets, predict, clip_ids=clip_ids[:total_samples])

    # 在权重所在目录写出本次划分的指标和预测，文件名明确标注 validation 或 test。
    out_dir = Path(model_path).parent
    metrics = {
        "model_path": model_path,
        "evaluation_split": split,
        "target_order": "valence_arousal",
        "test_file_list": test_file_list,
        "num_samples": total_samples,
        "num_clips": len(set(clip_ids[:total_samples])),
        "test_loss": mean_loss,
        "evaluation_loss": mean_loss,
        **getattr(accuracy_fn, "last_metrics", {}),
    }
    metrics_path = out_dir / f"{Path(model_path).stem}_{split}_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    preds_path = out_dir / f"{Path(model_path).stem}_{split}_predictions.csv"
    with open(preds_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "gt_valence", "gt_arousal", "pred_valence", "pred_arousal"])
        for clip_id, gt_row, pred_row in zip(clip_ids, targets, predict):
            writer.writerow(
                [clip_id, float(gt_row[0]), float(gt_row[1]), float(pred_row[0]), float(pred_row[1])]
            )

    print(f"{split.title()} loss: {mean_loss:.6f} | Metrics saved -> {metrics_path}")
    sys.stdout.flush()
    logging.shutdown()


# 定义训练或评估模式、主机配置、数据划分、权重覆盖路径和调试开关。
# 默认评估使用课程验证集。
def parse_args():
    default_cfg = str(Path(__file__).resolve().parent / "config.yml")
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--config", help="yml config path", type=str, default=default_cfg)
    parser.add_argument("--host", help="name of the host server", type=str, default="local")
    parser.add_argument(
        "--mode",
        choices=["train", "test"],
        default="train",
        help="运行模式：train 训练或 test 测试推理",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="test 模式下可选指定模型快照路径，默认使用 config.yml 中 test.file_model",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="快速烟雾测试模式（少量样本 + 极短迭代，用于验证全链路）",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.mode == "test":
        test(cli_args)
    else:
        train(cli_args)
