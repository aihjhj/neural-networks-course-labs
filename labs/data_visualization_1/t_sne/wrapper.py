# 负责 t-SNE 的训练循环和设备选择，模型本身只负责计算低维分布与损失。
import torch


# 封装 Adam、优化轮数和每轮损失历史。
# 所有输入张量在进入循环前移动到模型所在设备。
class Wrapper:
    # 保存全量批处理容量和学习率，在允许并有 CUDA 时将网络移到显卡，然后创建 Adam。
    def __init__(self, model, cuda=True, epochs=600, batchsize=None, lr=0.1):
        self.batchsize = batchsize
        self.epochs = epochs
        self.cuda = cuda and torch.cuda.is_available()
        self.model = model
        if self.cuda:
            self.model.cuda()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.loss_history = []

    # 校验所有样本对都能放进一次前向。
    # 每轮清梯度、计算 KL、反传并更新一遍坐标，返回标量损失列表。
    def fit(self, pij, i, j):
        # 低维相似度分母需要在全部样本对上求和，因此这里不能用任意拆分的小批。
        if self.batchsize is not None and self.batchsize < len(pij):
            raise ValueError("Exact t-SNE requires all pairs in one batch")

        self.model.train()
        device = next(self.model.parameters()).device
        pij, i, j = (torch.from_numpy(a).to(device) for a in (pij, i, j))
        self.loss_history = []
        for epoch in range(self.epochs):
            self.optimizer.zero_grad()
            loss = self.model(pij, i, j)
            loss.backward()
            self.optimizer.step()
            # 保存的是本次更新前的损失数值，用于绘制训练曲线，不保留计算图。
            loss_val = loss.item()
            self.loss_history.append(loss_val)
            if (epoch + 1) % 50 == 0 or epoch in (0, self.epochs - 1):
                print(f"Train Epoch: {epoch + 1:4d}/{self.epochs}  Loss: {loss_val:.6f}")

        return self.loss_history
