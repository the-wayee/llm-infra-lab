# Benchmark 实验报告

学习目标：理解计时范围、预热、重复测量、中位数与 GPU 同步，能判断一组性能数据是否可信。

以下数据由助手于 **2026-11-03（北京时间）** 在本机实测，用于实验复盘，不代表个人学习验收完成。耗时会随系统负载变化。

## 1. 实验环境

| 项目 | 本次环境 |
|---|---|
| 操作系统 | macOS 15.6，arm64 |
| CPU | Apple M1 Pro，8 核（6 性能核 + 2 能效核） |
| GPU | Apple M1 Pro，14 核 GPU，使用 MPS 后端 |
| 内存 | 16 GB 统一内存 |
| Python | 3.14.6，项目 `.venv` |
| NumPy | 2.5.4 |
| PyTorch | 2.14.1 |
| PyTorch CPU 线程数 | 6（本次读取的默认值，未手动调整） |
| 后端可用性 | MPS：可用；CUDA：不可用 |

本次未测试 Windows + RTX 4060，不能将 MPS 数据当成 CUDA 数据。

## 2. 实验顺序与运行方式

从仓库根目录执行，使用已安装 NumPy 和 PyTorch 的虚拟环境：

```bash
source .venv/bin/activate
python labs/05-benchmark/01_naive_timer.py
python labs/05-benchmark/02_warmup.py
python labs/05-benchmark/03_statistics.py
python labs/05-benchmark/04_cpu_gpu_benchmark.py
```

当前根目录 `requirements.txt` 中的包名是 `snumpy`，与脚本需要的 `numpy` 不一致；新建环境时需先处理该拼写问题。本次使用已有环境，没有修改依赖文件。

| 脚本 | 实验内容 | 重点 |
|---|---|---|
| [01_naive_timer.py](01_naive_timer.py) | Python 循环求平方和，计时一次 | 用 `perf_counter()` 求时间差；一次结果不足以说明稳定性能 |
| [02_warmup.py](02_warmup.py) | NumPy 的 512 × 512、float32 矩阵乘法 | 先观察 5 次，再预热 10 次，正式测量 20 次 |
| [03_statistics.py](03_statistics.py) | 对固定的 10 个样本计算统计量 | 理解异常值对均值、中位数和分位数的影响 |
| [04_cpu_gpu_benchmark.py](04_cpu_gpu_benchmark.py) | PyTorch CPU / GPU 矩阵乘法 | 重复测量、同步与 GFLOPS；当前 GPU 计时有缺陷，见下文 |

### CPU / GPU 测试配置

- 操作：`c = a @ b`，两个输入矩阵形状均为 `(1024, 1024)`。
- Dtype：本次默认值为 `torch.float32`；脚本没有显式传入 dtype。
- 随机种子：`torch.manual_seed(42)`。
- Warmup：每个设备 10 次；正式测量：每个设备 30 次。
- 设备顺序：先 CPU，再 CUDA（若可用），否则 MPS（若可用）；无 GPU 时只运行 CPU。
- 输入直接在目标设备创建，位于计时区间之外；测量不包含显式 CPU ↔ GPU 数据传输。
- 输出张量的分配及 Python 调用开销处于计时区间内；导入、输入生成、预热和结果打印不计入。

## 3. 测试结果

### 3.1 单次计时与预热

`01_naive_timer.py` 本次结果：平方和为 `333332833333500000`，耗时约 **0.064827 秒**。这是 Python 循环实验，与矩阵乘法的耗时不能直接比较。

`02_warmup.py` 本次观察：

| 阶段 | 耗时 |
|---|---|
| 预热前第 1 次 | 2.322 ms |
| 预热前第 2–5 次 | 0.210 / 0.131 / 0.581 / 0.150 ms |
| 正式测量 20 次的均值 | 0.178 ms |
| 正式测量范围（按打印值） | 0.127–0.344 ms |

第一次明显较慢，可能涉及库初始化、线程池或缓存等因素；仅凭耗时无法确定各因素的贡献。预热之后仍有波动，因此预热不能代替重复测量。前 5 次观察本身也已经执行了矩阵乘法，并非所有样本都是冷启动。

### 3.2 统计量练习

`03_statistics.py` 使用人工样本，单位按毫秒解释：

```text
9, 10, 10, 11, 12, 13, 14, 15, 16, 60
```

| Mean | Median / P50 | Min | Max | Std（ddof=0） | P90 | P99 |
|---:|---:|---:|---:|---:|---:|---:|
| 17.000 | 12.500 | 9.000 | 60.000 | 14.498 | 20.400 | 56.040 |

60 ms 的大值将均值拉到 17 ms，中位数仍为 12.5 ms。中位数表示排序后的中间位置，对少量极端值更稳健，但不能代替尾延迟指标。这里的 P90 / P99 是 NumPy 默认线性插值结果，未必等于某一个原始样本；10 个样本不足以可靠估计真实工作负载的 P99。这组数据不是矩阵乘法实测数据。

### 3.3 当前源码的输出：GPU 数据不能用于性能比较

| Device | Mean (ms) | Median (ms) | GFLOPS | 解读 |
|---|---:|---:|---:|---|
| CPU | 3.138 | 2.740 | 783.68 | 本轮 CPU 测量 |
| MPS | 0.118 | 0.099 | 21605.34 | 未等待 GPU 完成，耗时偏低、GFLOPS 偏高 |

当前循环在 `start` 之前同步，但在 `c = a @ b` 后立即读取 `end`。GPU 任务异步提交，读取结束时间时计算可能尚未完成；下一轮开始前的同步虽会等待上一轮任务，却没有计入上一轮时间。因此不能据此宣称 GPU 比 CPU 快约 28 倍。

### 3.4 补充实验：计算结束后同步

为验证计时边界，本次仅在内存中为源码加入下列同步后重新运行，**磁盘上的 Python 文件未修改**：

```python
synchronize(device)          # 清空此前工作，位于计时区间之外
start = time.perf_counter()
c = a @ b
synchronize(device)          # 等待本次计算完成，计入耗时
end = time.perf_counter()
```

其他配置保持不变。补充实验结果如下，CPU 和 MPS 均来自这一次运行：

| Device | Mean (ms) | Median (ms) | GFLOPS |
|---|---:|---:|---:|
| CPU | 2.138 | 1.926 | 1114.98 |
| MPS | 2.357 | 2.053 | 1046.08 |

补充实验的复现命令（在仓库根目录、激活环境后执行）：

```bash
python - <<'PYCODE'
from pathlib import Path

path = Path("labs/05-benchmark/04_cpu_gpu_benchmark.py")
source = path.read_text()
old = "        c = a @ b\n        end = time.perf_counter()"
new = "        c = a @ b\n        synchronize(device)\n        end = time.perf_counter()"
assert source.count(old) == 1, "源码已变化，请重新检查计时边界"
exec(compile(source.replace(old, new), str(path), "exec"))
PYCODE
```

本次保留的是汇总输出，04 脚本没有打印或保存全部 30 个样本，因此无法从这些表格重新计算其标准差或 P99。表内 GFLOPS 使用未四舍五入的中位数计算，直接用显示的三位小数回算可能略有差异。

## 4. 观察与分析

### CPU 与 GPU 哪个更快？

在补充实验的这一轮中，CPU 中位数为 1.926 ms，MPS 为 2.053 ms，CPU 略快。该结果仅适用于本机、当前矩阵大小和计时方式，不能推出 CPU 普遍快于 GPU。GPU 的任务提交和同步需要时间，小规模计算未必足以摊薄这些开销。

两次运行的 CPU 中位数也不同（2.740 ms 与 1.926 ms），说明运行状态会影响结果。固定随机种子控制输入生成，不能固定系统调度、温度或背景负载；需要多轮实验才能判断差异是否稳定。

### GPU 测试包含哪些开销？

补充实验从 CPU 读取时钟开始，到 GPU 完成且同步返回后结束，包含 Python 调用、任务提交、输出分配、GPU 执行和结束同步等开销。这是主机观察到的单次调用耗时，不能解释为纯 GPU 内核耗时。开始前的同步排除在区间外，用于避免先前任务干扰本轮测量。

### GFLOPS 怎么算？

两个 `n × n` 矩阵相乘，按每次乘法和加法各计一次浮点操作，近似需要 `2 × n³` 次操作：

```text
FLOPs ≈ 2 × 1024³ = 2,147,483,648
GFLOPS = FLOPs / (median_ms × 10⁻³) / 10⁹
```

GFLOPS 表示每秒十亿次浮点操作，是由问题规模和测得耗时推算的有效吞吐率，不是硬件峰值。计时偏小会直接使结果虚高；它也不能代替数值正确性验证。当前脚本仅打印结果形状，没有校验 CPU / GPU 输出误差。

## 5. 实验结论与下一步

1. 单次计时容易受到首次初始化与系统波动影响，应先预热，再重复测量，并说明统计口径。
2. GPU 计时必须等待本次工作完成；本次补充实验显示，缺少结束同步会使 MPS 耗时严重偏低。
3. 在本次同步后的 1024 × 1024、float32 实验中，CPU 与 MPS 的中位数处于相近量级，尚无证据说明 GPU 有稳定优势。
4. 下一步先将结束同步补入正式脚本，再保存原始耗时、增加 CPU / GPU 数值一致性检查，并对 256、512、1024、2048 等规模分别重复测量；保持 dtype、线程数和计时范围一致。
5. RTX 4060 / CUDA 需要在对应机器独立测量，并另记驱动、软件版本与结果。

同步接口参考：[PyTorch MPS synchronize](https://docs.pytorch.org/docs/stable/generated/torch.mps.synchronize.html)；CUDA 的异步执行与准确计时说明见 [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html#asynchronous-execution)。
