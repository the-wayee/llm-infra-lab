import torch
from torch import nn

import matplotlib.pyplot as plt

torch.manual_seed(42)

# 创建训练数据
x = torch.linspace(-2, 2, 10).unsqueeze(1)
y = x ** 2

# 创建神经网络
model = nn.Sequential(
    nn.Linear(1,32),
    # nn.ReLU(),
    nn.Linear(32, 32),
    # nn.ReLU(),
    nn.Linear(32,1)
)

# 损失函数和优化器
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

# 开始训练
for epoch in range(2000):
    y_pred = model(x)
    loss: torch.Tensor = loss_fn(y_pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print(
            f"Epoch {epoch+1}, "
            f"Loss: {loss.item():.6f}"
        ) 

# 预测
model.eval()

with torch.no_grad():
    predict = model(x)

# 绘制结果
# 两条线几乎重合，谁后画谁就盖在上面。
# 所以先画预测（细实线），再把真值用【粗虚线】画在上层，蓝线就能透出来。
plt.plot(
    x.numpy(),
    predict.numpy(),
    label="Neural Network",
    color="tab:orange",
    linewidth=2,
)

plt.plot(
    x.numpy(),
    y.numpy(),
    label="True y=x²",
    color="tab:blue",
    linewidth=3,
    linestyle="--",
    marker="o",
)

plt.legend()
plt.xlabel("x")
plt.ylabel("y")
plt.show()