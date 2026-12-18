# 定义单个媒体样本的抽象预处理接口。
import abc


# 封装对单项原始数据做预处理的约定，具体格式由派生类决定。
class AbstractDataProcessor:
    """Base class for data processors."""

    __metaclass__ = abc.ABCMeta

    # 由实现类准备预处理需要的参数和资源。
    @abc.abstractmethod
    def __init__(self):
        """Everything that we need to init."""
        pass

    # 由实现类把单个源输入转换成后续模型或批加载器可使用的数组。
    @abc.abstractmethod
    def process(self):
        """Returns processed data."""
        pass
