import torch

# 准备训练数据
x_data = torch.tensor([1.0, 2.0, 3.0])
y_data = torch.tensor([8.0, 11.0, 14.0])

# 准备模型参数
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

# 超参数
lr = 0.01
epochs = 10000

# 训练循环
for epoch in range (epochs):

    # 前向传播
    y_pred = w * x_data + b

    # 计算损失
    loss = ((y_pred - y_data) ** 2).mean()

    # 反向传播
    loss.backward()

    if epoch == 0:
        print("第一次计算的 Loss:", loss.item())
        print("w 的梯度:", w.grad.item())
        print("b 的梯度:", b.grad.item())


    # 更新参数
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad

    # 清除梯度
    w.grad.zero_()
    b.grad.zero_()

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch {epoch + 1}: "
            f"Loss = {loss.item():.6f}"
        )

# 5. 查看训练结果
print("最终 w:", w.item())
print("最终 b:", b.item())

# 6. 用训练好的参数预测
with torch.no_grad():
    result = w * 10 + b


print("x=10 时，预测 y=", result.item())