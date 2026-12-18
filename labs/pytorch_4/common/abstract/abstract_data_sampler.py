# 描述批采样器的调用约定，用于选择数据条目和返回批记录。
import abc


# 让采样策略独立于数据的磁盘读取和模型训练步骤。
class AbstractDataSampler:
    """Base class for data loaders for pyTorch nets."""

    __metaclass__ = abc.ABCMeta

    # 接受解析后的数据列表，由实现类建立游标和采样状态。
    @abc.abstractmethod
    def __init__(self, data):
        """Everything that we need to init."""
        pass

    # 请求指定大小的下一批。
    # external_info 可传递单轮遍历等控制信息。
    @abc.abstractmethod
    def sampling(self, batch_size, external_info=None):
        """Returns next batch from training data.

        Make sure your function returns Batch

        """
        pass
