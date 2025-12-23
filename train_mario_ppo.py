"""
PPO (Proximal Policy Optimization) 算法训练超级马里奥智能体

基于 Gymnasium API，使用 PPO 算法训练智能体通关超级马里奥游戏。
"""

import os
import random
import glob  # 用于查找文件
import re    # 用于解析文件名
from dataclasses import dataclass
from typing import Callable, Tuple

import gymnasium as gym
from gymnasium import spaces
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium.wrappers import (
    GrayscaleObservation,
    ResizeObservation,
    FrameStackObservation,
    RecordEpisodeStatistics,
)
from gymnasium import ObservationWrapper
# from gymnasium.vector import SyncVectorEnv
from gymnasium.vector import AsyncVectorEnv
from nes_py.wrappers import JoypadSpace
from torch.distributions import Categorical
from tqdm import tqdm


# ---------------------------
# 配置类
# ---------------------------
@dataclass
class PPOConfig:
    """PPO 算法配置参数"""
    # 训练参数
    total_timesteps: int = 10_000_000  # 总训练步数
    rollout_steps: int = 512  # 每次rollout的步数
    n_envs: int = 8  # 并行环境数量
    
    # PPO 超参数
    gamma: float = 0.99  # 折扣因子
    gae_lambda: float = 0.95  # GAE lambda参数
    clip_coef: float = 0.2  # PPO clip系数
    update_epochs: int = 10  # 每次更新时的epoch数
    minibatch_size: int = 256  # 小批次大小
    
    # 损失函数权重
    vf_coef: float = 0.5  # 价值函数损失权重
    ent_coef: float = 0.02  # 熵损失权重
    max_grad_norm: float = 0.5  # 梯度裁剪阈值
    
    # 优化器参数
    learning_rate: float = 1e-4  # 学习率
    
    # 环境预处理参数
    frame_stack: int = 4  # 帧堆叠数量
    frame_size: int = 84  # 图像尺寸
    
    # 日志和保存
    log_interval: int = 10  # 日志输出间隔
    save_interval: int = 100  # 模型保存间隔
    ckpt_dir: str = "checkpoints"  # 检查点保存目录
    
    # 随机种子
    seed: int = 42


def set_seed(seed: int) -> None:
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SkipFrame(gym.Wrapper):
    def __init__(self, env, skip):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        done = False
        truncated = False
        info = {}
        for i in range(self._skip):
            # 因为是在 CompatibilityWrapper 之后应用，这里接收5个返回值
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            done = terminated or truncated
            if done:
                break
        return obs, total_reward, terminated, truncated, info


# ---------------------------
# 环境创建函数
# ---------------------------
def make_env(config: PPOConfig) -> Callable[[], gym.Env]:
    """创建环境的工厂函数"""
    def _thunk() -> gym.Env:
        # 1. 创建基础环境 (Old Gym)
        env = gym_super_mario_bros.make("SuperMarioBros-1-1-v3")
        
        # 2. 包装 TimeLimit 底层 (处理 gym.wrappers.time_limit 兼容性)
        import gym.wrappers.time_limit as time_limit_module
        if hasattr(env, 'env') and isinstance(env, time_limit_module.TimeLimit):
            class BaseCompatibilityWrapper(gym.Env):
                def __init__(self, env):
                    self.env = env
                    self.observation_space = env.observation_space
                    self.action_space = env.action_space
                    self.metadata = getattr(env, 'metadata', {})
                    self.render_mode = getattr(env, 'render_mode', None)
                
                def reset(self, seed=None, options=None):
                    try:
                        if seed is not None:
                            result = self.env.reset(seed=seed)
                        else:
                            result = self.env.reset()
                    except TypeError:
                        result = self.env.reset()
                    if isinstance(result, tuple):
                        return result
                    return result, {}
                
                def step(self, action):
                    result = self.env.step(action)
                    if len(result) == 4:
                        obs, reward, done, info = result
                        truncated = bool(info.get('TimeLimit.truncated', False)) if done else False
                        return obs, reward, bool(done) and not truncated, truncated, info
                    return result
                
                def render(self): return self.env.render()
                def close(self): return self.env.close()
            
            env.env = BaseCompatibilityWrapper(env.env)
        
        # 3. 应用动作空间包装器 (Old Gym) -> 此时 env 依然是 Old Gym 类型
        env = JoypadSpace(env, SIMPLE_MOVEMENT)
        
        # 4. === 关键修正 === 
        # 必须先将环境转换为 Gymnasium 类型，才能使用后续的 Gymnasium Wrappers
        # =================================================================
        class GymnasiumCompatibilityWrapper(gym.Env):
            """确保环境被识别为 gymnasium.Env"""
            def __init__(self, env):
                self.env = env
                # 转换观察空间
                if not isinstance(env.observation_space, spaces.Box):
                    obs_space = env.observation_space
                    self.observation_space = spaces.Box(
                        low=0, high=255, shape=obs_space.shape, 
                        dtype=obs_space.dtype if hasattr(obs_space, 'dtype') else np.uint8
                    )
                else:
                    self.observation_space = env.observation_space
                
                # 转换动作空间
                action_space = env.action_space
                if hasattr(action_space, 'n'):
                    self.action_space = spaces.Discrete(action_space.n)
                else:
                    self.action_space = action_space
                
                self.metadata = getattr(env, 'metadata', {})
                self.render_mode = getattr(env, 'render_mode', None)
            
            def reset(self, seed=None, options=None):
                try:
                    if seed is not None: result = self.env.reset(seed=seed)
                    else: result = self.env.reset()
                except TypeError: result = self.env.reset()
                
                if isinstance(result, tuple):
                    if len(result) == 2: return result
                    return result[0], {}
                return result, {}
            
            def step(self, action):
                result = self.env.step(action)
                if len(result) == 4:
                    obs, reward, done, info = result
                    truncated = bool(info.get('TimeLimit.truncated', False)) if done else False
                    return obs, reward, bool(done) and not truncated, truncated, info
                return result
            
            def render(self): return self.env.render()
            def close(self): return self.env.close()
        
        # 转换发生在这里
        env = GymnasiumCompatibilityWrapper(env)
        
        # 5. === 现在可以安全地应用 Gymnasium Wrappers 了 ===
        
        # SkipFrame 放在兼容性转换之后
        env = SkipFrame(env, skip=4)
        
        env = RecordEpisodeStatistics(env)
        
        if isinstance(env.observation_space, spaces.Box):
            env = GrayscaleObservation(env, keep_dim=False)
        
        env = ResizeObservation(env, (config.frame_size, config.frame_size))
        
        class NormalizeObservation(ObservationWrapper):
            def __init__(self, env):
                super().__init__(env)
                self.observation_space = spaces.Box(
                    low=0.0, high=1.0, shape=env.observation_space.shape, dtype=np.float32
                )
            def observation(self, obs):
                return obs.astype(np.float32) / 255.0
        
        env = NormalizeObservation(env)
        env = FrameStackObservation(env, stack_size=config.frame_stack)
        
        return env
    
    return _thunk


# ---------------------------
# 神经网络模型
# ---------------------------
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class MarioCNN(nn.Module):
    """用于处理Mario游戏图像的CNN网络"""

    def __init__(self, action_dim: int, frame_stack: int = 4):
        super().__init__()
        # 卷积层：处理图像特征
        self.conv = nn.Sequential(
            layer_init(nn.Conv2d(frame_stack, 32, kernel_size=8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
            nn.ReLU(),
        )
        # 全连接层
        self.fc = nn.Sequential(
            layer_init(nn.Linear(64 * 7 * 7, 512)),
            nn.ReLU(),
        )
        # 策略头（输出动作概率）的 std 通常设为 0.01，这有助于在训练初期保持随机探索
        self.policy_head = layer_init(nn.Linear(512, action_dim), std=0.01)
        # 价值头（输出状态价值）的 std 设为 1
        self.value_head = layer_init(nn.Linear(512, 1), std=1)

    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入图像张量，形状为 (batch_size, channels, height, width)
        
        Returns:
            logits: 动作logits，形状为 (batch_size, action_dim)
            value: 状态价值，形状为 (batch_size, 1)
        """
        x = self.conv(x)
        x = x.view(x.size(0), -1)  # 展平
        x = self.fc(x)
        logits = self.policy_head(x)
        value = self.value_head(x)
        return logits, value


# ---------------------------
# PPO Agent
# ---------------------------
class PPOAgent:
    """PPO 智能体"""
    
    def __init__(self, action_dim: int, config: PPOConfig, device: torch.device):
        self.config = config
        self.device = device
        self.model = MarioCNN(action_dim, config.frame_stack).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=config.learning_rate, 
            eps=1e-5
        )
    
    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        选择动作
        
        Args:
            obs: 观察张量
        
        Returns:
            action: 选择的动作
            log_prob: 动作的对数概率
            value: 状态价值估计
        """
        logits, value = self.model(obs)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), value.squeeze(-1)
    
    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        评估动作
        
        Args:
            obs: 观察张量
            actions: 动作张量
        
        Returns:
            log_probs: 动作的对数概率
            entropy: 策略熵
            values: 状态价值估计
        """
        logits, values = self.model(obs)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, values.squeeze(-1)


# ---------------------------
# Rollout Buffer
# ---------------------------
class RolloutBuffer:
    """存储rollout数据的缓冲区"""
    
    def __init__(self, config: PPOConfig, obs_shape: Tuple[int, ...], device: torch.device):
        rollout = config.rollout_steps
        n_envs = config.n_envs
        
        # 初始化缓冲区
        self.obs = torch.zeros((rollout, n_envs) + obs_shape, device=device)
        self.actions = torch.zeros((rollout, n_envs), device=device, dtype=torch.long)
        self.logprobs = torch.zeros((rollout, n_envs), device=device)
        self.rewards = torch.zeros((rollout, n_envs), device=device)
        self.dones = torch.zeros((rollout, n_envs), device=device)
        self.values = torch.zeros((rollout, n_envs), device=device)
        self.advantages = torch.zeros((rollout, n_envs), device=device)
        self.returns = torch.zeros((rollout, n_envs), device=device)
    
    def compute_advantages(self, next_value: torch.Tensor, config: PPOConfig) -> None:
        """
        使用GAE (Generalized Advantage Estimation) 计算优势
        
        Args:
            next_value: 下一个状态的价值估计
            config: PPO配置
        """
        gae = 0
        for step in reversed(range(config.rollout_steps)):
            mask = 1.0 - self.dones[step]
            delta = (
                self.rewards[step] 
                + config.gamma * next_value * mask 
                - self.values[step]
            )
            gae = delta + config.gamma * config.gae_lambda * mask * gae
            self.advantages[step] = gae
            self.returns[step] = gae + self.values[step]
            next_value = self.values[step]
    
    def iter_minibatches(self, config: PPOConfig):
        """迭代生成小批次数据"""
        rollout, n_envs = config.rollout_steps, config.n_envs
        batch_size = rollout * n_envs
        indices = torch.randperm(batch_size)
        
        # 展平数据
        obs = self.obs.reshape(batch_size, *self.obs.shape[2:])
        actions = self.actions.flatten()
        logprobs = self.logprobs.flatten()
        advantages = self.advantages.flatten()
        returns = self.returns.flatten()
        values = self.values.flatten()
        
        # 生成小批次
        for start in range(0, batch_size, config.minibatch_size):
            end = start + config.minibatch_size
            mb_idx = indices[start:end]
            yield (
                obs[mb_idx],
                actions[mb_idx],
                logprobs[mb_idx],
                advantages[mb_idx],
                returns[mb_idx],
                values[mb_idx],
            )


# ---------------------------
# 训练函数 (支持断点续训)
# ---------------------------
def train(config: PPOConfig) -> None:
    """主训练函数"""
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 创建检查点目录
    os.makedirs(config.ckpt_dir, exist_ok=True)

    # 创建并行环境
    # envs = SyncVectorEnv([make_env(config) for _ in range(config.n_envs)])
    envs = AsyncVectorEnv(
        [make_env(config) for _ in range(config.n_envs)], 
        shared_memory=False # 对于图像输入，False 有时能避免一些复杂的内存错误
    )
    obs, _ = envs.reset(seed=config.seed)
    obs = torch.tensor(obs, device=device, dtype=torch.float32)
    obs_shape = obs.shape[1:]
    
    # 创建智能体和缓冲区
    agent = PPOAgent(envs.single_action_space.n, config, device)
    buffer = RolloutBuffer(config, obs_shape, device)
    
    # 计算总更新次数
    total_updates = config.total_timesteps // (config.rollout_steps * config.n_envs)
    global_step = 0
    start_update = 0
    
    # 断点续训逻辑：检查是否存在已有模型
    # 查找符合 ppo_mario_{数字}.pt 格式的文件
    pattern = re.compile(r"ppo_mario_(\d+)\.pt")
    checkpoints = []
    
    for filename in os.listdir(config.ckpt_dir):
        match = pattern.match(filename)
        if match:
            # 存储 (update_number, filename)
            checkpoints.append((int(match.group(1)), filename))
            
    if checkpoints:
        # 按数字大小排序，取最大的（最新的）
        latest_update_idx, latest_ckpt_name = max(checkpoints, key=lambda x: x[0])
        load_path = os.path.join(config.ckpt_dir, latest_ckpt_name)
        
        print(f"\n[INFO] 发现已有检查点: {load_path}")
        try:
            checkpoint = torch.load(load_path, map_location=device)
            
            # 加载模型权重
            agent.model.load_state_dict(checkpoint["model_state_dict"])
            # 加载优化器状态 (这对继续训练至关重要)
            agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            
            # 恢复步数信息
            global_step = checkpoint.get("global_step", 0)
            
            # 确定从第几次 update 开始
            # 如果保存的文件名数字是 update 次数，我们从下一次开始
            start_update = latest_update_idx 
            
            print(f"[INFO] 成功加载模型！")
            print(f"[INFO] 恢复至 Global Step: {global_step}, Update: {start_update}/{total_updates}")
            
        except Exception as e:
            print(f"[ERROR] 加载检查点失败: {e}")
            print("[INFO] 将从头开始训练。")
    else:
        print("\n[INFO] 未发现检查点，从头开始训练。")


    # 训练循环
    if start_update >= total_updates:
        print("训练已达到设定的总步数。如需继续训练，请增加 total_timesteps。")
        envs.close()
        return

    progress = tqdm(range(start_update, total_updates), desc="PPO Mario", ncols=120, initial=start_update, total=total_updates)
    for update in progress:
        # 收集rollout数据
        for step in range(config.rollout_steps):
            with torch.no_grad():
                action, logprob, value = agent.act(obs)
            
            next_obs, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)
            
            # 存储数据
            buffer.obs[step] = obs
            buffer.actions[step] = action
            buffer.logprobs[step] = logprob
            buffer.values[step] = value
            buffer.rewards[step] = torch.tensor(reward, device=device)
            buffer.dones[step] = torch.tensor(done, device=device, dtype=torch.float32)
            
            obs = torch.tensor(next_obs, device=device, dtype=torch.float32)
            global_step += config.n_envs
            
            # 记录episode统计信息
            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info and "episode" in info:
                        ep_r = info["episode"]["r"]
                        ep_len = info["episode"]["l"]
                        progress.set_postfix({
                            "episodic_return": f"{ep_r:.1f}",
                            "len": int(ep_len),
                            "step": global_step
                        })
        
        # 计算优势
        with torch.no_grad():
            _, _, next_value = agent.act(obs)
        buffer.compute_advantages(next_value, config)
        
        # 更新网络
        for _ in range(config.update_epochs):
            for mb in buffer.iter_minibatches(config):
                mb_obs, mb_actions, mb_logprobs, mb_adv, mb_returns, mb_values = mb
                
                # 评估动作
                new_logprobs, entropy, values = agent.evaluate_actions(mb_obs, mb_actions)
                
                # 计算比率
                ratio = (new_logprobs - mb_logprobs).exp()
                
                # 标准化优势
                adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                
                # 策略损失（PPO clip）
                pg_loss1 = adv * ratio
                pg_loss2 = adv * torch.clamp(
                    ratio, 
                    1 - config.clip_coef, 
                    1 + config.clip_coef
                )
                pg_loss = -torch.min(pg_loss1, pg_loss2).mean()
                
                # 价值函数损失（PPO clip）
                v_loss_unclipped = (values - mb_returns) ** 2
                v_clipped = mb_values + torch.clamp(
                    values - mb_values, 
                    -config.clip_coef, 
                    config.clip_coef
                )
                v_loss_clipped = (v_clipped - mb_returns) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                
                # 熵损失
                entropy_loss = entropy.mean()
                
                # 总损失
                loss = (
                    pg_loss 
                    + config.vf_coef * v_loss 
                    - config.ent_coef * entropy_loss
                )
                
                # 反向传播
                agent.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.model.parameters(), config.max_grad_norm)
                agent.optimizer.step()
        
        # 保存检查点
        current_update_idx = update + 1
        if current_update_idx % config.save_interval == 0:
            ckpt_path = os.path.join(config.ckpt_dir, f"ppo_mario_{current_update_idx}.pt")
            torch.save(
                {
                    "model_state_dict": agent.model.state_dict(),
                    "optimizer_state_dict": agent.optimizer.state_dict(),
                    "config": config,
                    "global_step": global_step,
                    "update_idx": current_update_idx
                },
                ckpt_path,
            )
            # print(f"\n检查点已保存: {ckpt_path}")
    
    # 训练结束保存最后的模型
    final_path = os.path.join(config.ckpt_dir, f"ppo_mario_final.pt")
    torch.save(
        {
            "model_state_dict": agent.model.state_dict(),
            "optimizer_state_dict": agent.optimizer.state_dict(),
            "config": config,
            "global_step": global_step,
        },
        final_path
    )
    envs.close()
    print("\n训练完成！")


if __name__ == "__main__":
    config = PPOConfig()
    train(config)

