# 后台工作者公共接口，约定启停信号、单步工作及生命周期钩子。
import abc


# 将后台主循环与具体的线程或进程管理分离。
class BaseAbstractWorker:
    """Basic interface for a worker class."""

    __metaclass__ = abc.ABCMeta

    # 将构造链传给父类，便于具体进程实现继续初始化自身状态。
    def __init__(self):
        super().__init__()

    # 定义停止请求接口。
    # 发出停止信号之后，由调用方另行等待工作者退出。
    @abc.abstractmethod
    def deactivate(self):
        """Sets execution flag to false.

        join() should be called separately.

        """

    # 由派生实现返回当前是否还允许运行下一步工作。
    @abc.abstractmethod
    def is_active(self):
        """Return the execution flag value.

        :return: the execution flag value.

        """
        pass

    # 由派生类实现单次任务循环，例如读取和返回一个媒体批。
    @abc.abstractmethod
    def do_work_once(self):
        """Implement a single iteration of the main loop here."""
        pass

    # 提供主循环开始前的可选初始化钩子。
    def on_start(self):
        """Implement in a derivative class, if you wish to do something before the main
        loop."""
        pass

    # 提供循环异常时的钩子，派生类可在这里记录故障。
    def on_crash(self):
        """Implement in a derivative class, if you wish to perform some operations in the
        case of an unhandled exception.

        You may use sys.exc_info() to get stacktrace.

        """
        pass

    # 提供退出时的清理钩子，正常停止和异常都会执行。
    def on_finish(self):
        """Implement in a derivative class, if you wish to do something."""
        pass

    # 依次执行启动、循环和结束钩子。
    # 捕获未处理异常时触发崩溃钩子，最后仍执行清理。
    def _run(self):
        """This method should be run in the new thread/process.

        In case of standard threads/processes, it should be called from run()
        function.

        """
        try:
            self.on_start()
            while self.is_active():
                self.do_work_once()
        except:
            self.on_crash()
        finally:
            self.on_finish()
