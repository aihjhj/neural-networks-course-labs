# 实验五使用的图像预处理，支持对同一组视频帧复用裁剪、翻转、灰度化和遮挡参数。
import logging
import random
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger("root")


# 从文件或已有数组生成 `[C, H, W]` 的连续 float32 图像数据。
class TorchImageProcessor:
    """图像读取、缩放、裁剪、数据增强与归一化处理器，输出 (C, H, W) float32 数组。"""

    # 记录目标分辨率、裁剪与边界设置、归一化均值和缩放系数、训练增强开关。
    def __init__(
        self,
        image_size,
        is_color=True,
        mean=127.5,
        scale=0.007843,
        crop_size=0,
        pad=0,
        color="BGR",
        use_cutout=False,
        use_mirroring=False,
        use_random_crop=False,
        use_center_crop=False,
        use_random_gray=False,
        consistent_group_augmentation=False,
    ):
        self.width = int(image_size[0])
        self.height = int(image_size[1])
        self.is_color = bool(is_color)

        # 同时支持标量 (如 127.5) 和 3 通道序列 (如 ImageNet [123.675, 116.28, 103.53])
        self.mean = self._parse_stat(mean)
        self.scale = self._parse_stat(scale)

        self.crop_size = int(crop_size) if crop_size else 0
        self.pad = int(pad) if pad else 0
        self.color = str(color).upper()
        self.use_cutout = bool(use_cutout)
        self.use_mirroring = bool(use_mirroring)
        self.use_random_crop = bool(use_random_crop)
        self.use_center_crop = bool(use_center_crop)
        self.use_random_gray = bool(use_random_gray)
        self.consistent_group_augmentation = bool(consistent_group_augmentation)
        self._warned_random_crop = False

    # 将标量统计量转换为浮点值，将逐通道数组整理为便于对 HWC 图像广播的形式。
    @staticmethod
    def _parse_stat(value):
        if isinstance(value, (list, tuple, np.ndarray)):
            arr = np.asarray(value, dtype=np.float32)
            if arr.ndim == 1 and arr.size > 1:
                return arr.reshape(1, 1, -1)
            return float(arr.reshape(-1)[0])
        return float(value)

    # 接受图像数组或路径。
    # 普通读取失败时允许经字节读取和 imdecode 处理 Windows 非 ASCII 路径。
    def _read_image(self, image_path):
        if isinstance(image_path, np.ndarray):
            return image_path.copy()

        flag = cv2.IMREAD_COLOR if self.is_color else cv2.IMREAD_GRAYSCALE
        path_str = str(image_path)
        image = cv2.imread(path_str, flag)
        if image is None and Path(path_str).is_file():
            # 兼容 Windows 下包含非 ASCII 字符的路径
            buf = np.fromfile(path_str, dtype=np.uint8)
            image = cv2.imdecode(buf, flag)

        if image is None:
            raise FileNotFoundError(f"无法读取图像: {path_str}")
        return image

    # 用均值色遮住一个局部区域。
    # 可共享既定中心，避免连续帧出现不同的随机遮挡位置。
    def _apply_cutout(self, image, center=None):
        h, w = image.shape[:2]
        hole_h = max(1, h // 4)
        hole_w = max(1, w // 4)
        if center is None:
            cy = random.randint(0, h - 1)
            cx = random.randint(0, w - 1)
        else:
            cy, cx = int(center[0]), int(center[1])
        y1 = max(0, cy - hole_h // 2)
        y2 = min(h, cy + hole_h // 2)
        x1 = max(0, cx - hole_w // 2)
        x2 = min(w, cx + hole_w // 2)

        if isinstance(self.mean, np.ndarray):
            fill_val = np.clip(self.mean.reshape(-1), 0, 255).astype(image.dtype)
            if image.ndim == 2:
                fill_val = fill_val.mean().astype(image.dtype)
        else:
            fill_val = image.dtype.type(np.clip(self.mean, 0, 255))

        image[y1:y2, x1:x2] = fill_val
        return image

    # 预先生成一组随机裁剪起点、遮挡中心及启用标记，由读者传给同一片段各帧。
    def sample_augmentation(self):
        """Sample one augmentation bundle shared by all frames of a clip."""
        target_size = self.crop_size if self.crop_size > 0 else self.width
        crop_top = crop_left = None
        if self.use_random_crop:
            padded_h = self.height + 2 * self.pad
            padded_w = self.width + 2 * self.pad
            if padded_h >= target_size and padded_w >= target_size:
                crop_top = random.randint(0, padded_h - target_size)
                crop_left = random.randint(0, padded_w - target_size)

        cutout_center = None
        if self.use_cutout:
            cutout_center = (
                random.randint(0, max(0, target_size - 1)),
                random.randint(0, max(0, target_size - 1)),
            )

        return {
            "mirror": self.use_mirroring and random.random() < 0.5,
            "random_gray": self.use_random_gray and random.random() < 0.2,
            "cutout": self.use_cutout and random.random() < 0.5,
            "crop_top": crop_top,
            "crop_left": crop_left,
            "cutout_center": cutout_center,
        }

    # 读取 RGB 或灰度图，调整大小并做可选填充及裁剪，再按共享或单帧随机参数增强，输出 CHW float32。
    def process(self, image_path, augmentation=None):
        image = self._read_image(image_path)

        # 1. 颜色通道转换
        if self.is_color:
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if self.color == "RGB":
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            if image.ndim == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 2. 缩放到目标尺寸 (width, height)
        if image.shape[1] != self.width or image.shape[0] != self.height:
            image = cv2.resize(
                image, (self.width, self.height), interpolation=cv2.INTER_LINEAR
            )

        # 3. 边界填充
        if self.pad > 0:
            image = cv2.copyMakeBorder(
                image,
                self.pad,
                self.pad,
                self.pad,
                self.pad,
                cv2.BORDER_REFLECT_101,
            )

        # 4. 随机裁剪 / 中心裁剪
        target_size = self.crop_size if self.crop_size > 0 else self.width
        h, w = image.shape[:2]
        # 裁剪优先使用从片段共享的起点。
        # 目标尺寸与当前相同且未填边时，随机裁剪没有可移动的范围。
        if self.use_random_crop and h >= target_size and w >= target_size:
            if h == target_size and w == target_size and not self._warned_random_crop:
                logger.warning(
                    "use_random_crop=True 但当前尺寸 (%dx%d) 等于 crop_size (%d) 且 pad=%d，"
                    "随机裁剪不会产生位移；建议将 pad 设为 8 或增大 width/height。",
                    w,
                    h,
                    target_size,
                    self.pad,
                )
                self._warned_random_crop = True
            if augmentation is not None and augmentation.get("crop_top") is not None:
                top = int(augmentation["crop_top"])
                left = int(augmentation["crop_left"])
            else:
                top = random.randint(0, h - target_size)
                left = random.randint(0, w - target_size)
            image = image[top : top + target_size, left : left + target_size]
        elif (self.use_center_crop or h != target_size or w != target_size) and (
            h >= target_size and w >= target_size
        ):
            top = (h - target_size) // 2
            left = (w - target_size) // 2
            image = image[top : top + target_size, left : left + target_size]
        elif h != target_size or w != target_size:
            image = cv2.resize(
                image, (target_size, target_size), interpolation=cv2.INTER_LINEAR
            )

        # 5. 训练数据增强
        # 传入增强字典时按该字典执行。
        # 否则独立抽样是否翻转、灰度化或遮挡。
        use_mirroring = (
            augmentation.get("mirror", False)
            if augmentation is not None
            else self.use_mirroring and random.random() < 0.5
        )
        if use_mirroring:
            image = cv2.flip(image, 1)

        use_random_gray = (
            augmentation.get("random_gray", False)
            if augmentation is not None
            else self.use_random_gray and random.random() < 0.2
        )
        if use_random_gray and self.is_color:
            if self.color == "RGB":
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            else:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        use_cutout = (
            augmentation.get("cutout", False)
            if augmentation is not None
            else self.use_cutout and random.random() < 0.5
        )
        if use_cutout:
            cutout_center = (
                augmentation.get("cutout_center")
                if augmentation is not None
                else None
            )
            image = self._apply_cutout(image, center=cutout_center)

        # 6. 归一化并转为 CHW float32
        image = image.astype(np.float32)
        if image.ndim == 2:
            mean_val = (
                float(self.mean.mean())
                if isinstance(self.mean, np.ndarray)
                else self.mean
            )
            scale_val = (
                float(self.scale.mean())
                if isinstance(self.scale, np.ndarray)
                else self.scale
            )
            image = (image - mean_val) * scale_val
            image = image[np.newaxis, :, :]
        else:
            image = (image - self.mean) * self.scale
            image = np.transpose(image, (2, 0, 1))

        return np.ascontiguousarray(image, dtype=np.float32)
