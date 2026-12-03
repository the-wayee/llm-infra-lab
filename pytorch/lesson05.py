import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)

# 准备数据
x = torch.linspace(-2, 2, 1000).unsqueeze(1)

# y = 3x + 2 + 随机噪声
y = 3 * x + 2 + torch.rand_like(x) * 0.3

# 随机打乱,分成数据集和测试集
indices = torch.randperm(1000)

train_indices = indices[:800]
test_indices = indices[800:]

train_x = x[train_indices]
train_y = y[train_indices]

test_x = x[test_indices]
test_y = y[test_indices]

# dataset & dataloader
train_dataset = TensorDataset(train_x, train_y)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)


# 定义模型

model = nn.Linear(1, 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(
    model.parameters(),
    lr = 0.05
)

# 开始训练

epochs = 30

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for batch_x, batch_y in train_loader:

        # 前向传播
        prediction = model(batch_x)

        # 计算损失
        loss = loss_fn(prediction, batch_y)

        # 清空梯度
        optimizer.zero_grad()

        # 方向传播
        loss.backward()

        # 更新参数
        optimizer.step()

         # 累计损失，按样本数加权
        total_loss += loss.item() * batch_x.size(0)

    avg_loss = total_loss / len(train_dataset)
    
    if (epoch + 1) % 5 == 0:
        print(
            f"Epoch {epoch + 1}, "
            f"Train Loss: {avg_loss:.6f}"
        )

# 测试模型
model.eval()

with torch.no_grad():
    test_predictions = model(test_x)
    test_loss = loss_fn(test_predictions, test_y)

print("Test Loss: ", test_loss.item())
print("学到的权重: ", model.weight.item())
print("学到的偏置: ", model.bias.item())