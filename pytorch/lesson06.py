import copy
import torch
from torch import nn
import matplotlib.pyplot as plt

torch.manual_seed(42)

# y = 3x + 2
x = torch.linspace(-2, 2, 1000).unsqueeze(1)
y = 3 * x + 2

# 创建相同参初始化参数的模型
base_model = nn.Linear(1, 1)

model_sgd = copy.deepcopy(base_model)
model_adam = copy.deepcopy(base_model)

#  损失函数
loss_fn :torch.nn.MSELoss= nn.MSELoss()

# 优化器

sgd = torch.optim.SGD(
    model_sgd.parameters(),
    lr=0.02
)

adam = torch.optim.Adam(
    model_adam.parameters(),
    lr=0.02
)

# 训练函数
def train(model :torch.nn.Module, optimizer : torch.optim.Optimizer) -> list:
    losses = []
    for epoch in range(100):
        prediction = model(x)
        loss : torch.Tensor= loss_fn(prediction, y)

        # 清除梯度
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    return losses

# 分别训练

sgd_losses = train(model_sgd, sgd)
adam_losses = train(model_adam, adam)

# 打印训练结果
for name, model in [("SGD", model_sgd), ("Adam", model_adam)]:
    print(name, "w = ", model.weight.item(), " b = ", model.bias.item())

# 绘图
plt.plot(sgd_losses, label="SGD")
plt.plot(adam_losses, label="Adam")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("SGD vs Adam")
plt.legend()

plt.grid(True)
plt.show()
