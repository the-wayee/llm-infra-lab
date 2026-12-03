import torch

from torch import nn


layer = nn.Linear(3, 5)

print("权重")
print(layer.weight)

print("权重形状")
print(layer.weight.shape)


print("偏置")
print(layer.bias)

print("偏置形状")
print(layer.bias.shape)

print("参数总量")
print(sum( p.numel() for p in layer.parameters()))