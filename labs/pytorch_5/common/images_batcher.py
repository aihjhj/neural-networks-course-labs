# 把采样、异步磁盘读取和训练消费连接起来。
# 虽然类名叫 ImagesBatcher，也能预取音频频谱。
# common
import logging


# multiprocessing
from multiprocessing import JoinableQueue
from queue import Empty

# local
from pytorch_5.common.abstract.abstract_data_batcher import AbstractDataBatcher
from pytorch_5.common.batcher.batch_disk_reader import BatchDiskReader

logger = logging.getLogger("root")


# 管理待加载任务队列、已加载批队列和读取进程，提前处理后续批次以减少训练等待。
class ImagesBatcher(AbstractDataBatcher):
    # 建立读写队列与读取者，保存预取容量、批大小和单轮结束控制。
    # 队列大小为 -1 时按可用批数推算。
    def __init__(
        self,
        queue_size,
        batch_size,
        data_sampler,
        image_processor=None,
        audio_processor=None,
        single_epoch=False,
        cache_data=False,  # Reserved for compatibility with the course API.
        disk_reader_process_num=1,
    ):
        """Class for creating sequence of data batches for training or validation.

        :param queue_size: queue size for Batch readers
        :param batch_size: size of batches generated
        :param dataset_parser: dataset structure-related parser with all images and labels
        :param image_processor: image reading and preprocessing routine
        :param data_sampler: knows how to sample batches from dataset
        :param single_epoch: if enabled, image batcher finish one epoch with None batch
        :param cache_data: unused compatibility option. Batches are prefetched via queues.
        :param disk_reader_process_num: how many disk readers do we need?

        """
        super(AbstractDataBatcher, self).__init__()

        # set parameters
        self.batch_size = batch_size
        self.epoch_is_finished = False
        self.batch_queue_balance = 0
        if single_epoch:
            self.sampler_external_info = type(
                "sampler_external_info", (object,), dict(single_epoch=True)
            )
        else:
            self.sampler_external_info = None

        # parse given dataset and init data sampler
        self.data_sampler = data_sampler

        # set queues
        if queue_size == -1:
            queue_size = (self.data_sampler.get_dataset_size() + self.batch_size - 1) // self.batch_size + 1
        if queue_size < 1:
            raise ValueError("The prefetch queue must contain at least one slot")
        self.prefetch_limit = queue_size
        self.task_queue = JoinableQueue(queue_size)
        self.batch_queue = JoinableQueue(queue_size)

        # init batch disk readers and start they
        self.data_readers = []
        print("disk_reader_process_num:", disk_reader_process_num)
        for i in range(disk_reader_process_num):
            self.data_readers.append(
                BatchDiskReader(
                    self.task_queue, self.batch_queue, image_processor, audio_processor
                )
            )

    # 启动后台读者，并立即投放第一批采样任务，让磁盘读取和计算重叠。
    def start(self):
        self.epoch_is_finished = False

        # start batch disk readers
        for reader in self.data_readers:
            reader.start()

        # fill task queue with batches to start async reading from disk
        self.fill_task_queue()

    # 只要没有达到预取上限，就从采样器获取新批。
    # None 表示当前单轮已达末尾。
    def fill_task_queue(self):
        while self.batch_queue_balance < self.prefetch_limit:
            batch = self.data_sampler.sampling(self.batch_size, self.sampler_external_info)
            if batch is None:
                self.epoch_is_finished = True
                break
            self.task_queue.put_nowait(batch)
            self.batch_queue_balance += 1

    # 等候一个处理好的批，消费后补充新的预取任务。
    # 超时检查后台进程是否存活，读取错误向调用方传播。
    # 单轮结束且已取完结果时向调用方返回 None，同时准备下一次遍历供下轮验证。
    def next_batch(self):
        """Returns next batch from data."""
        if self.epoch_is_finished and self.batch_queue_balance == 0:
            self.epoch_is_finished = False
            self.fill_task_queue()
            return None

        while True:
            try:
                batch = self.batch_queue.get(timeout=5)
                break
            except Empty:
                if any(not reader.is_alive() for reader in self.data_readers):
                    raise RuntimeError("A data reader exited before delivering its batch")
        # 标记当前结果已经消费并减少预取余额，如果读者包装了异常则转换为主进程的错误。
        self.batch_queue.task_done()
        self.batch_queue_balance -= 1
        if getattr(batch, "error", None):
            raise RuntimeError(batch.error)
        if not self.epoch_is_finished:
            # fill task queue
            self.fill_task_queue()
        return batch

    # 将模型反馈传给有 update 方法的采样器，兼容旧的分类统计流程。
    def update_sampler(self, target, logits, step, summary_writer):
        if hasattr(self.data_sampler, "update"):
            labels = target.cpu().data.numpy()
            is_update_sampler = self.data_sampler.update(
                labels, logits, step, summary_writer
            )
        # if is_update_sampler:
        #    self.clear_queue()

    # 尝试取出待处理和已返回的批，然后调用预取逻辑重新填充任务队列。
    def clear_queue(self):
        try:
            while True:
                self.task_queue.get_nowait()
                self.task_queue.task_done()
        except Exception as e:
            pass
        try:
            while True:
                self.batch_queue.get_nowait()
                self.batch_queue.task_done()
        except Exception as e:
            pass
        self.fill_task_queue()

    # 停止还存活的读者并关闭队列，允许训练或评估提前结束后释放资源。
    def close(self):
        """Release prefetched batches when training or evaluation stops."""
        for reader in self.data_readers:
            if reader.is_alive():
                reader.terminate()
                reader.join(timeout=5)
                if reader.is_alive():
                    reader.kill()
                    reader.join()
        for pending in (self.task_queue, self.batch_queue):
            pending.cancel_join_thread()
            pending.close()

    # 发出正常停机信号，清理任务和结果后等待队列任务及子进程结束。
    def finish(self):
        for data_reader in self.data_readers:
            data_reader.deactivate()

        while not self.task_queue.empty():
            self.task_queue.get()
            self.task_queue.task_done()

        is_anybody_alive = [
            data_reader.is_alive() for data_reader in self.data_readers
        ].count(True) > 0
        while not self.batch_queue.empty() or is_anybody_alive:
            try:
                self.batch_queue.get(timeout=1)
                self.batch_queue.task_done()
                is_anybody_alive = [
                    data_reader.is_alive() for data_reader in self.data_readers
                ].count(True) > 0
            except Exception as e:
                pass

        self.task_queue.join()
        self.batch_queue.join()
        for data_reader in self.data_readers:
            data_reader.join()
