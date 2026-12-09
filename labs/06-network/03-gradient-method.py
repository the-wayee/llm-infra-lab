import numpy as np

def numerical_gradient(f, x):
    h = 1e-5 # 0.00001
    grad = np.zeros_like(x)
    x = x.astype(np.float64)

    for idx in range(x.size):
        temp = x[idx]
        x[idx] = temp + h
        fxh1 = f(x)

        x[idx] = temp - h
        fxh2 = f(x)

        grad[idx] = (fxh1 - fxh2) / (2 * h)

        x[idx] = temp # 还原值
    return grad

def gradient_descend(f, init_x, lr = 0.01, steps = 100):
    x = init_x.copy()
    x_history = []
    for _ in range(steps):
        x_history.append(x.copy())
        grad = numerical_gradient(f, x)
        x -= lr * grad
    return x, np.array(x_history)

        
def function(x):
    return x[0]** 2 + x[1]** 2

init_x = np.array([-3.0, 4.0])
x, x_history = gradient_descend(function, init_x, steps=1000)
print("x: ",x)
# print("x_history: ", x_history)
