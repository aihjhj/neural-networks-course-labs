# 实验四的图像预处理。
# 将待处理帧转换为约定颜色、尺寸和归一化格式，按设置应用训练增强。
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
        use_center_crop=False,
        use_random_gray=False,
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
        self.use_center_crop = bool(use_center_crop)
        self.use_random_gray = bool(use_random_gray)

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

    # 在截断到图像边界的随机区域填入均值色，模拟局部遮挡。
    # 灰度图用平均亮度。
    def _apply_cutout(self, image):
        h, w = image.shape[:2]
        hole_h = max(1, h // 4)
        hole_w = max(1, w // 4)
        cy = random.randint(0, h - 1)
        cx = random.randint(0, w - 1)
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

    # 读取图像，统一通道和尺寸，按需要反射填边、对齐裁剪和做增强，最后按 `(像素 - mean) * scale` 归一化并转 CHW。
    def process(self, image_path):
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

        # 4. 对齐输入尺寸
        target_size = self.crop_size if self.crop_size > 0 else self.width
        h, w = image.shape[:2]
        if (self.use_center_crop or h != target_size or w != target_size) and (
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
        # 实验四翻转对照用 0.5 概率做水平翻转，未启用增强的模型和验证数据使用原方向。
        if self.use_mirroring and random.random() < 0.5:
            image = cv2.flip(image, 1)

        if self.use_random_gray and self.is_color and random.random() < 0.2:
            if self.color == "RGB":
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            else:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        if self.use_cutout and random.random() < 0.5:
            image = self._apply_cutout(image)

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