# 给训练循环定义批生产器接口，包含逐批读取及启动、结束操作。
import abc


# 将训练器使用的取批接口与后台加载机制分开。
class AbstractDataBatcher:
    """Base class for data loaders for pyTorch nets."""

    __metaclass__ = abc.ABCMeta

    # 约定派生类初始化批大小、队列等状态。
    @abc.abstractmethod
    def __init__(self):
        """Everything that we need to init."""
        pass

    # 约定返回下一批。
    # 本包的加载器返回 Batch，单轮验证结束时返回 None。
    @abc.abstractmethod
    def next_batch(self):
        """Returns next batch from training data.

        Make sure your function returns (batch_num, data, labels)

        """
        pass

    # 可由派生类实现，用于启动后台数据准备。
    def start(self):
        """Starts batch generation routine."""
        pass

    # 可由派生类实现，用于停止生成批并等待资源释放。
    def finish(self):
        """Finish batch generation routine."""
        pass
