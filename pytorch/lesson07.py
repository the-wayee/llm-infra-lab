import copy
import torch
from torch import nn
import matplotlib.pyplot as plt

# 创建数据
# 训练集只有20条
train_x = torch.linspace(-3, 3, 20).unsqueeze(1)
train_y = torch.sin(2 * train_x) + 0.35 * torch.rand_like(train_x)

# 验证集 150 条
val_x = -3 + 6 * torch.rand(150, 1)
val_y = torch.sin(2 * val_x) + 0.35 * torch.rand_like(val_x)

# 测试集 150 条
test_x = -3 + 6 * torch.rand(150, 1)
test_y = torch.sin(test_x * 2) + 0.35 * torch.rand_like(test_x)

# 定义神经网络
model = nn.Sequential(
    nn.Linear(1, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
)

loss_fn = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)


# 记录训练信息
train_losses = []
val_losses = []

best_val_loss = float("inf")
best_epoch = 0
best_state = None


# 开始训练
for epoch in range(1, 601):
    # 训练模式
    model.train()

    prediction = model(train_x)
    loss :torch.Tensor= loss_fn(prediction, train_y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 验证模式
    model.eval()

    with torch.no_grad():
        train_loss = loss_fn(model(train_x), train_y).item()
        train_losses.append(train_loss)

        val_loss = loss_fn(
            model(val_x), val_y
        ).item()
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())


    if epoch % 100 == 10:
        print(
            f"Epoch {epoch}: "
            f"Train={train_loss:.4f}, "
            f"Val={val_loss:.4f}"
        )

# 找到最好的模型
print("验证集最佳 Epoch:", best_epoch)
print("最佳验证 Loss:", best_val_loss)
print("最后一轮验证 Loss:", val_losses[-1])

# 恢复验证机表现最好的参数
model.load_state_dict(best_state)

# 最终测试
model.eval()
with torch.no_grad():
    test_loss = loss_fn(model(test_x), test_y).item()

print("最终 Test Loss:", test_loss)

# 绘制loss曲线
plt.plot(train_losses, label="Train loss")
plt.plot(val_losses, label="Validation loss")

plt.axvline(
    best_epoch - 1,
    linestyle='--',
    label=f"Best Epoch: {best_epoch}"
)

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Overfitting Experiment")
plt.legend()
plt.grid(True)

plt.show()