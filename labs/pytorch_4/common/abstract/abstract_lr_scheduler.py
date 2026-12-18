# 定义自定义学习率调度器与训练器之间的公共接口。
import abc


# 保存对调度器最小行为的约定，具体更新公式由派生类实现。
class AbstractLRScheduler:
    """Base class for data loaders for pyTorch nets."""

    __metaclass__ = abc.ABCMeta

    # 接受要调整学习率的优化器，由具体实现保存周期与当前状态。
    @abc.abstractmethod
    def __init__(self, optimizer):
        """Everything that we need to init."""
        pass

    # 由具体实现前进一步并更新优化器参数组中的学习率。
    @abc.abstractmethod
    def step(self):
        """Update learning rate."""
        pass
