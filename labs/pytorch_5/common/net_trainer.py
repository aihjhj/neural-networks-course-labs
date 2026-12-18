# 两种深度视觉模型和音频模型共用的训练流程。
# 负责批处理、优化、验证选优、检查点和训练曲线。
import csv
import logging
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tensorboardX import SummaryWriter

from pytorch_5.common.losses import *

logger = logging.getLogger("root")


# 持有训练计数、TensorBoard 写入器与历史记录，把模型定义和训练管理分开。
class NetTrainer:
    TRAIN_CSV_FIELDS = ["epoch", "step", "iter", "train_loss", "lr"]
    EPOCH_CSV_FIELDS = ["epoch", "batches", "samples", "train_loss", "lr"]
    VAL_CSV_FIELDS = [
        "epoch",
        "step",
        "iter",
        "val_loss",
        "val_mean_ccc",
        "val_acc_valence",
        "val_acc_arousal",
        "val_ccc_valence",
        "val_ccc_arousal",
        "val_mae_valence",
        "val_mae_arousal",
        "val_rmse_valence",
        "val_rmse_arousal",
        "frame_acc_valence",
        "frame_acc_arousal",
        "frame_ccc_valence",
        "frame_ccc_arousal",
        "monitor_value",
        "monitor_name",
        "is_best",
    ]

    # 初始化日志和权重目录，记录数据划分与设备，创建训练、验证写入器及历史列表。
    def __init__(
        self,
        logs_dir,
        cuda_id,
        experiment_name,
        snapshot_dir,
        config_data=None,
        split_summary=True,
    ):
        os.makedirs(logs_dir, exist_ok=True)
        os.makedirs(snapshot_dir, exist_ok=True)

        if split_summary:
            self.train_summary = SummaryWriter(
                os.path.join(logs_dir, experiment_name + "_train")
            )
            self.val_summary = SummaryWriter(
                os.path.join(logs_dir, experiment_name + "_val")
            )
        else:
            self.train_summary = SummaryWriter(os.path.join(logs_dir, experiment_name))
            self.val_summary = SummaryWriter(os.path.join(logs_dir, experiment_name))

        self.logs_dir = logs_dir
        self.use_cuda = (cuda_id != -1) and torch.cuda.is_available()
        self.cuda_id = cuda_id if self.use_cuda else -1
        self.experiment_name = experiment_name
        self.snapshot_dir = snapshot_dir
        self.config_data = config_data
        self.net_output = None
        self.target = None
        self.current_epoch = 0
        self.current_iter = 0

        self.train_history = []
        self.epoch_history = []
        self.val_history = []

    # 将模型、优化器和训练相关状态写入临时文件后替换正式权重，同时记录轮次、迭代和当前配置。
    def _save_snapshot(
        self,
        model,
        optimizer,
        scheduler,
        train_data_batcher,
        batch_processor,
        loss_function,
        tag,
        monitor_value=None,
    ):
        snapshot_folder = os.path.join(self.snapshot_dir, self.experiment_name)
        os.makedirs(snapshot_folder, exist_ok=True)
        save_path = os.path.join(
            snapshot_folder, f"{self.experiment_name}_{tag}.model"
        )
        temporary_path = save_path + ".tmp"
        torch.save(
            {
                "format_version": 2,
                "config_data": self.config_data,
                "model_state_dict": model.state_dict(),
                "current_epoch": self.current_epoch,
                "current_iter": self.current_iter,
                "monitor_value": monitor_value,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            },
            temporary_path,
        )
        os.replace(temporary_path, save_path)
        logger.critical("%s: saved snapshot -> %s", self.experiment_name, save_path)

    # 统一输出步骤、轮次、验证三类 CSV，以及损失、片段阈值准确率和 CCC 趋势图。
    # 图中标出验证选中的权重轮次。
    def _export_curves_and_csv(self):
        out_dir = os.path.join(self.snapshot_dir, self.experiment_name)
        os.makedirs(out_dir, exist_ok=True)

        # 每个 CSV 独立替换，读日志时可以识别最近完成的轮次与最佳检查点。
        for filename, fields, rows in (
            ("train_history.csv", self.TRAIN_CSV_FIELDS, self.train_history),
            ("epoch_history.csv", self.EPOCH_CSV_FIELDS, self.epoch_history),
            ("val_history.csv", self.VAL_CSV_FIELDS, self.val_history),
        ):
            if not rows:
                continue
            path = os.path.join(out_dir, filename)
            temporary_path = path + ".tmp"
            with open(temporary_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temporary_path, path)

        if not self.epoch_history and not self.val_history:
            return

        fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))

        if self.epoch_history:
            axes[0].plot(
                [row["epoch"] for row in self.epoch_history],
                [row["train_loss"] for row in self.epoch_history],
                label="Train Loss",
            )
        if self.val_history:
            val_epochs = [row["epoch"] for row in self.val_history]
            axes[0].plot(
                val_epochs,
                [row["val_loss"] for row in self.val_history],
                marker="o",
                label="Valid Loss",
            )
        axes[0].set_title(f"{self.experiment_name} Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        if self.val_history:
            val_epochs = [row["epoch"] for row in self.val_history]
            axes[1].plot(
                val_epochs,
                [row["val_acc_valence"] for row in self.val_history],
                marker="o",
                label="Valence Acc (<0.1)",
            )
            axes[1].plot(
                val_epochs,
                [row["val_acc_arousal"] for row in self.val_history],
                marker="s",
                label="Arousal Acc (<0.1)",
            )
        axes[1].set_title("Validation Threshold Accuracy (Clips)")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        if self.val_history:
            val_epochs = [row["epoch"] for row in self.val_history]
            axes[2].plot(
                val_epochs,
                [row["val_ccc_valence"] for row in self.val_history],
                marker="o",
                label="Valence CCC",
            )
            axes[2].plot(
                val_epochs,
                [row["val_ccc_arousal"] for row in self.val_history],
                marker="s",
                label="Arousal CCC",
            )
            axes[2].plot(
                val_epochs,
                [row["val_mean_ccc"] for row in self.val_history],
                marker="^",
                label="Mean CCC",
            )
        axes[2].set_title("Validation CCC (Clips)")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("CCC")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "training_curves.png"), dpi=150)
        plt.close(fig)

    # 取采样器给出的本轮单元数除以批大小并向上取整，让最后一个未满批也参与训练。
    @staticmethod
    def _infer_steps_per_epoch(train_data_batcher):
        dataset_size = train_data_batcher.data_sampler.get_dataset_size()
        batch_size = train_data_batcher.batch_size
        if dataset_size < 1 or batch_size < 1:
            raise ValueError("A full epoch needs a non-empty training split and positive batch size")
        return math.ceil(dataset_size / batch_size)

    # 若采样器提供重置方法，清空其覆盖顺序和遍历位置，用于需要重新从头采样的调用。
    @staticmethod
    def _reset_coverage(data_batcher):
        if data_batcher is None:
            return
        sampler = getattr(data_batcher, "data_sampler", None)
        if sampler is not None and hasattr(sampler, "reset_coverage"):
            sampler.reset_coverage()

    # 单帧情况下每项对应一个样本。
    # 窗口情况下每连续 depth 帧组成一个模型输入，只取窗口首帧的片段 ID。
    @staticmethod
    def _extract_clip_ids(batch, depth):
        depth = max(1, int(depth))
        samples = batch.data_samples
        if depth == 1:
            return [sample.idx for sample in samples]
        num_groups = len(samples) // depth
        return [samples[i * depth].idx for i in range(num_groups)]

    # 从评价器读两列片段 CCC，跳过不可用或非有限的项。
    # 两项都不可用时由调用方改用验证损失选优。
    @staticmethod
    def _mean_ccc(details):
        values = []
        for key in ("val_ccc_valence", "val_ccc_arousal"):
            value = details.get(key)
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                values.append(value)
        return float(np.mean(values)) if values else None

    # 平台型调度器需要接收监控值，普通按轮调度器只调用 `step()` 前进一次。
    @staticmethod
    def _step_scheduler(scheduler, metric):
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(metric)
        else:
            scheduler.step()

    # 支持按轮训练和旧的按迭代参数。
    # 每步前向、反传、更新参数，每轮做样本数加权统计并根据验证结果保存最佳权重。
    def train(
        self,
        model,
        optimizer,
        scheduler,
        train_data_batcher,
        val_data_batcher,
        batch_processor,
        loss_function,
        epochs=None,
        steps_per_epoch=0,
        validate_every_epochs=1,
        snapshot_every_epochs=0,
        early_stopping_patience=0,
        step_print=100,
        accuracy_function=None,
        val_iter=None,
        max_iter=None,
        step_size=None,
        snapshot_iter=None,
    ):
        # 有 CUDA 且支持 bfloat16 时才使用混合精度前向。
        # 损失计算接收 float32 预测。
        self.batch_size = train_data_batcher.batch_size
        use_amp = self.use_cuda and torch.cuda.is_bf16_supported()
        legacy_mode = epochs is None and max_iter is not None
        if legacy_mode:
            epochs = 1
            steps_per_epoch = int(max_iter) + 1
        else:
            epochs = int(epochs)
            if epochs < 1:
                raise ValueError("epochs must be a positive integer")
            steps_per_epoch = (
                self._infer_steps_per_epoch(train_data_batcher)
                if int(steps_per_epoch) <= 0
                else int(steps_per_epoch)
            )

        train_data_batcher.start()
        if val_data_batcher is not None:
            val_data_batcher.start()

        model.train()
        self.current_epoch = 0
        self.current_iter = 0
        best_monitor = float("-inf")
        best_val_loss = float("inf")
        stale_epochs = 0
        stop_training = False

        logger.critical(
            "%s: training with epochs=%d | steps_per_epoch=%d | "
            "early_stopping_patience=%d",
            self.experiment_name,
            epochs,
            steps_per_epoch,
            early_stopping_patience,
        )

        for epoch in range(1, epochs + 1):
            if stop_training:
                break
            self.current_epoch = epoch
            logger.critical("%s | Epoch %d/%d started", self.experiment_name, epoch, epochs)
            model.train()
            epoch_loss_sum = 0.0
            epoch_samples = 0
            epoch_batches = 0

            # 批处理器负责整理张量及标签。
            # 先清空上一批梯度，再前向计算、检查有限损失、反向和更新。
            for step_in_epoch in range(1, steps_per_epoch + 1):
                batch = train_data_batcher.next_batch()
                if batch is None:
                    break

                current_lr = optimizer.param_groups[0]["lr"]
                data, target = batch_processor.pre_processing(batch)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits = model(data)
                loss = loss_function(
                    logits.float(), target,
                    step=self.current_iter,
                    summary_writer=self.train_summary if step_print > 0 else None,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, batch {step_in_epoch}")
                loss.backward()
                optimizer.step()
                self.current_iter += 1

                # 用标签行数给批损失加权，避免较小的末批与完整批在平均值中权重相同。
                loss_val = float(loss.item())
                epoch_batches += 1
                epoch_samples += target.shape[0]
                epoch_loss_sum += loss_val * target.shape[0]
                should_log = (
                    step_print > 0
                    and (step_in_epoch % step_print == 0 or step_in_epoch == 1)
                )
                if should_log:
                    self.train_summary.add_scalar(
                        "loss", loss_val, global_step=self.current_iter
                    )
                    self.train_history.append(
                        {
                            "epoch": epoch,
                            "step": step_in_epoch,
                            "iter": self.current_iter,
                            "train_loss": loss_val,
                            "lr": current_lr,
                        }
                    )
                    logger.critical(
                        "%s: epoch: %d/%d | step: %d/%d | global_step: %d | "
                        "Loss: %.6f | lr: %.6f",
                        self.experiment_name,
                        epoch,
                        epochs,
                        step_in_epoch,
                        steps_per_epoch,
                        self.current_iter,
                        loss_val,
                        current_lr,
                    )

                # 旧迭代模式按照全局步数触发学习率调度、快照及验证，保留原有调用方式。
                if legacy_mode and step_size and step_size > 0:
                    if self.current_iter % int(step_size) == 0:
                        self._step_scheduler(scheduler, loss_val)

                if legacy_mode and snapshot_iter and snapshot_iter > 0:
                    if self.current_iter % int(snapshot_iter) == 0:
                        self._save_snapshot(
                            model,
                            optimizer,
                            scheduler,
                            train_data_batcher,
                            batch_processor,
                            loss_function,
                            tag=f"iter_{self.current_iter}",
                        )

                if legacy_mode and val_data_batcher is not None and val_iter:
                    if self.current_iter % int(val_iter) == 0:
                        valid_loss, details = self.val(
                            model,
                            val_data_batcher,
                            batch_processor,
                            loss_function,
                            accuracy_function,
                        )
                        monitor_value = self._mean_ccc(details)
                        if monitor_value is None:
                            monitor_value = -valid_loss
                        if monitor_value > best_monitor:
                            best_monitor = monitor_value
                            best_val_loss = valid_loss
                            self._save_snapshot(
                                model,
                                optimizer,
                                scheduler,
                                train_data_batcher,
                                batch_processor,
                                loss_function,
                                tag="best",
                                monitor_value=monitor_value,
                            )
                        model.train()
                        self._export_curves_and_csv()

            # 不足计划批次数或没有样本时明确报错，避免把不完整的遍历记为正式完成的一轮。
            if epoch_batches != steps_per_epoch or epoch_samples == 0:
                raise RuntimeError(f"Epoch {epoch} ended after {epoch_batches}/{steps_per_epoch} batches")
            epoch_loss = epoch_loss_sum / epoch_samples
            self.epoch_history.append({
                "epoch": epoch, "batches": epoch_batches, "samples": epoch_samples,
                "train_loss": epoch_loss, "lr": current_lr,
            })
            self.train_summary.add_scalar("epoch_loss", epoch_loss, epoch)
            logger.critical(
                "%s | Epoch %d/%d | Train loss %.6f | Samples %d | LR %.6g",
                self.experiment_name, epoch, epochs, epoch_loss, epoch_samples, current_lr,
            )
            valid_loss = None
            details = {}
            if (
                not legacy_mode
                and val_data_batcher is not None
                and validate_every_epochs > 0
                and epoch % int(validate_every_epochs) == 0
            ):
                # 切换到评估模式，避免 Dropout 和 BatchNorm 更新影响验证，验证后恢复训练。
                model.eval()
                valid_loss, details = self.val(
                    model,
                    val_data_batcher,
                    batch_processor,
                    loss_function,
                    accuracy_function,
                )
                model.train()

                # 默认选择验证片段的平均 CCC 较高的权重。
                # CCC 在容差内相同时以更低的验证损失决定。
                monitor_value = self._mean_ccc(details)
                monitor_name = "val_mean_ccc"
                if monitor_value is None:
                    monitor_value = -valid_loss
                    monitor_name = "-val_loss"

                is_best = monitor_value > best_monitor + 1e-9
                if (
                    not is_best
                    and abs(monitor_value - best_monitor) <= 1e-9
                    and valid_loss < best_val_loss
                ):
                    is_best = True

                if is_best:
                    best_monitor = monitor_value
                    best_val_loss = valid_loss
                    stale_epochs = 0
                    self._save_snapshot(
                        model,
                        optimizer,
                        scheduler,
                        train_data_batcher,
                        batch_processor,
                        loss_function,
                        tag="best",
                        monitor_value=monitor_value,
                    )
                else:
                    stale_epochs += 1

                # 在历史表中保存监控值、监控名称和选优标记，后续复查可还原每轮的选优过程。
                self.val_history[-1]["monitor_value"] = monitor_value
                self.val_history[-1]["monitor_name"] = monitor_name
                self.val_history[-1]["is_best"] = bool(is_best)
                self.val_summary.add_scalar(
                    "valid_mean_ccc", monitor_value, global_step=self.current_epoch
                )

                # 设置了耐心轮数时，连续多轮无提升才触发提前停止，正式配置可设零关闭。
                if (
                    early_stopping_patience > 0
                    and stale_epochs >= int(early_stopping_patience)
                ):
                    logger.critical(
                        "%s: early stopping at epoch %d after %d stale epochs.",
                        self.experiment_name,
                        epoch,
                        stale_epochs,
                    )
                    stop_training = True

            # 正常按轮推进学习率。
            # 若没有验证损失，平台型调度使用训练轮均损失。
            if not legacy_mode:
                metric = valid_loss if valid_loss is not None else epoch_loss
                self._step_scheduler(scheduler, metric)
                self.train_summary.add_scalar(
                    "learning_rate_epoch", optimizer.param_groups[0]["lr"], epoch
                )
                if (
                    snapshot_every_epochs > 0
                    and epoch % int(snapshot_every_epochs) == 0
                ):
                    self._save_snapshot(
                        model,
                        optimizer,
                        scheduler,
                        train_data_batcher,
                        batch_processor,
                        loss_function,
                        tag=f"epoch_{epoch:03d}",
                    )

            self._export_curves_and_csv()
            self.train_summary.flush()
            self.val_summary.flush()

        self._export_curves_and_csv()
        self.train_summary.close()
        self.val_summary.close()

    # 消费验证批，按实际样本数累计损失，再用片段标识对预测、标签做统一评价，返回损失及细项。
    def val(
        self,
        model,
        val_data_batcher,
        batch_processor,
        loss_function,
        accuracy_function,
    ):
        valid_loss_weighted_sum = 0.0
        total_samples = 0
        targets_list = []
        predict_list = []
        clip_ids = []
        depth = getattr(batch_processor, "depth", 1)

        # 验证只做推理，同时保存每一行预测所属的片段编号，便于片段级聚合。
        with torch.no_grad():
            while True:
                batch = val_data_batcher.next_batch()
                if batch is None:
                    break

                batch_clip_ids = self._extract_clip_ids(batch, depth)
                data, target = batch_processor.pre_processing(batch)
                logits = model(data)
                loss = loss_function(logits, target)

                batch_n = int(target.shape[0])
                targets_list.append(target.detach().cpu().numpy())
                predict_list.append(logits.detach().cpu().numpy())
                clip_ids.extend(batch_clip_ids[:batch_n])
                valid_loss_weighted_sum += float(loss.item()) * batch_n
                total_samples += batch_n

        if total_samples == 0:
            raise RuntimeError(f"{self.experiment_name}: validation returned 0 samples")

        targets = np.concatenate(targets_list, axis=0)
        predict = np.concatenate(predict_list, axis=0)
        valid_loss = valid_loss_weighted_sum / total_samples

        # 优先让评价器接收片段 ID。
        # 仅在旧接口确实不支持该参数时回退到旧签名。
        try:
            valid_acc = accuracy_function(targets, predict, clip_ids=clip_ids)
        except TypeError as exc:
            if "clip_ids" not in str(exc):
                raise
            valid_acc = accuracy_function(targets, predict)
        details = getattr(accuracy_function, "last_metrics", {})
        val_ccc_v = details.get("val_ccc_valence", 0.0)
        val_ccc_a = details.get("val_ccc_arousal", 0.0)
        mean_ccc = self._mean_ccc(details)

        logger.critical(
            "%s | Epoch %d validation | Loss: %.6f | "
            "Acc(<0.1) V/A: %.3f%% / %.3f%% | CCC V/A: %.4f / %.4f | Mean CCC: %s",
            self.experiment_name,
            self.current_epoch,
            valid_loss,
            valid_acc[0],
            valid_acc[1],
            val_ccc_v,
            val_ccc_a,
            "n/a" if mean_ccc is None else f"{mean_ccc:.4f}",
        )
        self.val_summary.add_scalar(
            "valid_accuracy_valence", valid_acc[0], global_step=self.current_epoch
        )
        self.val_summary.add_scalar(
            "valid_accuracy_arousal", valid_acc[1], global_step=self.current_epoch
        )
        self.val_summary.add_scalar(
            "valid_ccc_valence", val_ccc_v, global_step=self.current_epoch
        )
        self.val_summary.add_scalar(
            "valid_ccc_arousal", val_ccc_a, global_step=self.current_epoch
        )
        self.val_summary.add_scalar("loss", valid_loss, global_step=self.current_epoch)

        self.val_history.append(
            {
                "epoch": self.current_epoch,
                "step": "",
                "iter": self.current_iter,
                "val_loss": valid_loss,
                "val_mean_ccc": "" if mean_ccc is None else mean_ccc,
                "val_acc_valence": float(valid_acc[0]),
                "val_acc_arousal": float(valid_acc[1]),
                "val_ccc_valence": val_ccc_v,
                "val_ccc_arousal": val_ccc_a,
                "val_mae_valence": details.get("val_mae_valence", ""),
                "val_mae_arousal": details.get("val_mae_arousal", ""),
                "val_rmse_valence": details.get("val_rmse_valence", ""),
                "val_rmse_arousal": details.get("val_rmse_arousal", ""),
                "frame_acc_valence": details.get("frame_acc_valence", ""),
                "frame_acc_arousal": details.get("frame_acc_arousal", ""),
                "frame_ccc_valence": details.get("frame_ccc_valence", ""),
                "frame_ccc_arousal": details.get("frame_ccc_arousal", ""),
                "monitor_value": "",
                "monitor_name": "",
                "is_best": False,
            }
        )
        return valid_loss, details
