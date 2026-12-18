# 为后台工作者提供 multiprocessing 进程实现，并通过共享整数维护主、子进程可见的运行信号。
import abc

from multiprocessing import Process, Value

from pytorch_4.common.abstract.base_abstract_worker import BaseAbstractWorker


# 结合进程类和通用工作者生命周期，供磁盘读取进程继承。
class AbstractProcessWorker(BaseAbstractWorker, Process):
    """Base worker class which implements "multiprocessing" execution model."""

    __metaclass__ = abc.ABCMeta

    # 初始化父类，并用共享 Value 保存进程运行标记。
    def __init__(self):
        super().__init__()
        self._active = Value(
            "i", 1
        )  # It could be zero but we set it to 1 for backward compatibility

    # 获取共享值的锁后将其清零，通知循环在下一次检查时退出。
    def deactivate(self):
        with self._active.get_lock():
            self._active.value = 0

    # 读取共享标志，为工作者主循环提供继续条件。
    def is_active(self):
        return self._active.value

    # 子进程启动后恢复运行标志并进入基类的工作循环。
    def run(self):
        self._active.value = 1
        self._run()
