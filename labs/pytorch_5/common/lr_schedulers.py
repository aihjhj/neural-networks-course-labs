# 实现可直接调整优化器参数组的学习率工具和带余弦重启的备用调度器。
import math

from pytorch_5.common.abstract.abstract_lr_scheduler import AbstractLRScheduler


# 将学习率写入优化器参数组，可对早期步数和全连接组使用独立缩放。
class ApplyLR:
    # 保存整体参数组和全连接组的起始倍率及持续步数。
    def __init__(self, scale_lr=[1, 1], scale_lr_fc=[1, 1]):
        self.scale_lr = scale_lr
        self.scale_lr_fc = scale_lr_fc

    # 以余弦衰减方式使起始倍率逐渐回到正常值。
    # 名称带 fc 的参数组可额外缩放，无组名时统一写入 lr。
    def apply(self, optimizer, lr, batch_idx):
        # callback to set the learning rate in an optimizer, without rebuilding the whole optimizer
        if batch_idx < self.scale_lr[1]:
            damping = 0.5 * (
                1.0 + math.cos(math.pi * (batch_idx / float(self.scale_lr[1])))
            )
            if self.scale_lr[0] < 1.0:
                lr *= 1.0 - (1.0 - self.scale_lr[0]) * damping
            else:
                lr *= 1.0 + (self.scale_lr[0] - 1.0) * damping
        try:
            for param_group in optimizer.param_groups:
                if "fc" in param_group["name"]:
                    param_group["lr"] = lr
                    if batch_idx < self.scale_lr_fc[1]:
                        damping = 0.5 * (
                            1.0
                            + math.cos(math.pi * (batch_idx / float(self.scale_lr_fc[1])))
                        )
                        if self.scale_lr_fc[0] > 1.0:
                            param_group["lr"] *= (
                                1.0 + (self.scale_lr_fc[0] - 1.0) * damping
                            )
                        else:
                            param_group["lr"] *= (
                                1.0 - (1.0 - self.scale_lr_fc[0]) * damping
                            )
                else:
                    param_group["lr"] = lr
        except:
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr


# 维护周期内位置和起止学习率，每次推进时更新优化器参数组。
class SGDR_scheduler(AbstractLRScheduler):
    # 记录优化器、初始周期与边界学习率，并创建用于写入实际参数组的 ApplyLR。
    def __init__(
        self, optimizer, lr_start, lr_end, lr_period, scale_lr=[1, 1], scale_lr_fc=[1, 1]
    ):
        self.optimizer = optimizer
        self.lr_start = lr_start
        self.lr_end = lr_end
        self.lr_period = lr_period
        self.lr_curr = lr_start
        self.apply_lr = ApplyLR(scale_lr, scale_lr_fc)
        self.batch_idx = 0

    # 在当前周期内做余弦下降。
    # 跨周期时将周期加倍、起止学习率乘 0.2，再更新调度位置。
    def step(self):
        # returns normalised anytime sgdr schedule given period and batch_idx
        # best performing settings reported in paper are T_0 = 10, T_mult=2
        # so always use T_mult=2
        while self.batch_idx / float(self.lr_period) > 1.0:
            self.batch_idx = self.batch_idx - self.lr_period
            self.lr_period *= 2.0
            self.lr_start *= 0.2
            self.lr_end *= 0.2

        radians = math.pi * (self.batch_idx / float(self.lr_period))
        self.lr_curr = self.lr_end + 0.5 * (self.lr_start - self.lr_end) * (
            1.0 + math.cos(radians)
        )
        self.apply_lr.apply(self.optimizer, self.lr_curr, self.batch_idx)
        self.batch_idx += 1

    # 用列表返回最近一次设置的基础学习率，便于与其他调度器接口一致。
    def get_lr(self):
        return [self.lr_curr]
