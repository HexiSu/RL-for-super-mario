# 超级马里奥 PPO 强化学习训练

基于 PPO (Proximal Policy Optimization) 算法训练智能体通关经典游戏《超级马里奥》。

## 特性

- ✅ 使用最新的 **Gymnasium** API（Gym 已于 2022 年停止维护）
- ✅ 实现完整的 **PPO 算法**，包括 GAE (Generalized Advantage Estimation)
- ✅ 支持**并行环境**训练，加速训练过程
- ✅ 完整的**环境预处理**：灰度化、调整大小、归一化、帧堆叠
- ✅ **自动保存检查点**，支持断点续训
- ✅ 详细的**训练进度显示**和统计信息

## 环境要求

- Python 3.10 或 3.11（**不支持 Python 3.12**，因为 `nes-py` 存在兼容性问题）
- CUDA 支持的 GPU（推荐，可大幅加速训练）

## 安装

1. **创建 conda 环境（推荐）**：
```bash
conda create -n mario_rl python=3.11 -y
conda activate mario_rl
```

2. **安装依赖**：
```bash
pip install -r requirements.txt
```

**注意**：如果在 Windows 上遇到 `nes-py` 编译错误，需要安装 Visual C++ Build Tools：
- 下载地址：https://visualstudio.microsoft.com/visual-cpp-build-tools/
- 或者使用 conda 安装预编译包：
```bash
conda install -c conda-forge nes-py gym-super-mario-bros -y
pip install torch gymnasium numpy tqdm opencv-python
```

## 使用方法

### 开始训练

直接运行训练脚本：
```bash
python train_mario_ppo.py
```

训练过程会：
- 显示实时训练进度和统计信息
- 每 100 个更新自动保存检查点到 `checkpoints/` 目录
- 在控制台显示 episodic return 和 episode 长度

### 配置参数

可以在 `train_mario_ppo.py` 中的 `PPOConfig` 类中调整超参数：

```python
@dataclass
class PPOConfig:
    total_timesteps: int = 2_000_000  # 总训练步数
    rollout_steps: int = 128          # 每次rollout的步数
    n_envs: int = 8                   # 并行环境数量（GPU显存不足时可调低）
    learning_rate: float = 2.5e-4     # 学习率
    frame_size: int = 84              # 图像尺寸
    frame_stack: int = 4              # 帧堆叠数量
    # ... 更多参数
```

## 算法说明

### PPO (Proximal Policy Optimization)

PPO 是一种策略梯度算法，通过以下方式优化策略：

1. **收集经验**：使用当前策略在环境中收集轨迹数据
2. **计算优势**：使用 GAE 计算每个时间步的优势估计
3. **策略更新**：通过 clipped surrogate objective 更新策略，防止更新幅度过大
4. **价值函数更新**：同时更新价值函数估计

### 网络架构

- **输入**：4 帧堆叠的 84×84 灰度图像
- **卷积层**：3 层 CNN 提取图像特征
- **全连接层**：512 维隐藏层
- **输出头**：
  - 策略头：输出动作概率分布
  - 价值头：输出状态价值估计

## 训练建议

1. **GPU 训练**：强烈推荐使用 GPU，训练速度可提升 10-100 倍
2. **并行环境**：`n_envs=8` 是较好的平衡点，可根据 GPU 显存调整
3. **训练时间**：在 GPU 上，200 万步大约需要数小时到一天
4. **早期表现**：训练初期奖励可能为 0，这是正常现象，需要足够的时间学习

## 检查点文件

训练过程中会自动保存检查点：
- 位置：`checkpoints/ppo_mario_{update}.pt`
- 包含：模型权重、优化器状态、配置参数、训练步数

## 常见问题

### Q: 训练速度很慢？
A: 确保使用 GPU，并检查 CUDA 是否正确安装：
```python
import torch
print(torch.cuda.is_available())  # 应该返回 True
```

### Q: 内存不足？
A: 减少 `n_envs`（并行环境数量）或 `minibatch_size`

### Q: 训练不收敛？
A: 
- 增加训练步数 `total_timesteps`
- 调整学习率 `learning_rate`
- 检查环境是否正确创建

### Q: Python 3.12 兼容性问题？
A: 使用 Python 3.10 或 3.11（见环境要求）

## 文件结构

```
rl/
├── train_mario_ppo.py    # 主训练脚本
├── requirements.txt      # 依赖包列表
├── README.md            # 本文档
└── checkpoints/         # 检查点保存目录（自动创建）
```

## 参考

- [Gymnasium 文档](https://gymnasium.farama.org/)
- [PPO 论文](https://arxiv.org/abs/1707.06347)
- [gym-super-mario-bros](https://github.com/Kautenja/gym-super-mario-bros)

## 许可证

本项目仅供学习和研究使用。

