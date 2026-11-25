import torch

x = torch.tensor([[3.0],[5.0], [7.0], [9.0]])
y = torch.tensor([[70.0], [110.0], [150.0], [190.0]])

# 创建模型
model = torch.nn.Linear(1, 1)

# 定义损失函数
loss_fn = torch.nn.MSELoss()

# 学习率
lr = 0.01
# 定义优化器
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=lr,
)

# 开始训练
epoch_size = 2000
for epoch in range(epoch_size):
    # 前向传播
    prediction = model(x)
    # 计算损失
    loss :torch.Tensor= loss_fn(prediction, y)



    # 清除梯度
    optimizer.zero_grad()

    # 反向传播
    loss.backward()

    # 更新参数
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print(
            f"Epoch {epoch + 1}, "
            f"Loss: {loss.item():.4f}"
        )
        print(f"梯度: {model.weight.grad.tolist()}")

# 查看训练后的参数
print(f"权重: {model.weight.item()}")
print(f"偏置: {model.bias.item()}")

# 预测数据
with torch.no_grad():
    test_x = torch.tensor([[6.0]])
    predict :torch.Tensor= model(test_x)

print(f"预测 60 平方房价: {predict.item()}")