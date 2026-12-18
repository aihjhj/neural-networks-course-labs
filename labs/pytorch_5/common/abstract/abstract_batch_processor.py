# 约定批次进入网络之前及处理之后的转换接口。
import abc


# 公共批处理器接口，具体实现决定张量形状、标签布置和设备迁移。
class AbstractBatchProcessor:
    """Base class for data processors."""

    __metaclass__ = abc.ABCMeta

    # 约定派生类在初始化时保存所需批处理配置。
    @abc.abstractmethod
    def __init__(self):
        """Everything that we need to init."""
        pass

    # 约定从一批样本生成模型所需的输入张量和监督目标。
    @abc.abstractmethod
    def pre_processing(self):
        """Returns processed batch."""
        pass

    # 约定实现可选的批后处理步骤，具体训练入口可以不使用。
    @abc.abstractmethod
    def post_processing(self):
        """Returns processed batch."""
        pass
