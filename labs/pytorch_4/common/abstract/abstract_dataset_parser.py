# 定义标注清单解析器接口，统一暴露媒体根目录、数据规模和标签信息。
import abc


# 将各数据源的标注格式与下游预处理逻辑解耦。
class AbstractDatasetParser:
    """Base class for data loaders for pyTorch nets."""

    __metaclass__ = abc.ABCMeta

    # 由具体解析器接收根目录和清单并初始化解析状态。
    @abc.abstractmethod
    def __init__(self):
        """Everything that we need to init."""
        pass

    # 返回数据文件的根目录，用于解析清单中的相对文件名。
    @abc.abstractmethod
    def get_dataset_root(self):
        """Returns dataset root folder."""
        pass

    # 返回解析器口径下的样本计数。
    @abc.abstractmethod
    def get_dataset_size(self):
        """Returns number of examples in dataset."""
        pass

    # 返回标签名称或字段描述，具体内容由数据源决定。
    @abc.abstractmethod
    def get_labels_names(self):
        """Returns next batch from validation data.

        Make sure your function returns (is_finished, data, labels)

        """
        pass

    # 读取清单并创建元数据记录。
    # 媒体内容是否一并加载取决于具体实现的配置。
    @abc.abstractmethod
    def read_data_samples(self):
        """Read all data samples from dataset.

        Returns list of common.DataSample without loaded images. Image path and
        labels only.

        """
        pass
