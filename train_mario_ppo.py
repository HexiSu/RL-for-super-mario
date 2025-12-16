"""
PPO (Proximal Policy Optimization) 算法训练超级马里奥智能体

基于 Gymnasium API，使用 PPO 算法训练智能体通关超级马里奥游戏。
"""

import os
import random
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
    rollout_steps: int = 256  # 每次rollout的步数
    n_envs: int = 32  # 并行环境数量
    
    # PPO 超参数
    gamma: float = 0.99  # 折扣因子
    gae_lambda: float = 0.95  # GAE lambda参数
    clip_coef: float = 0.1  # PPO clip系数
    update_epochs: int = 4  # 每次更新时的epoch数
    minibatch_size: int = 2048  # 小批次大小
    
    # 损失函数权重
    vf_coef: float = 0.5  # 价值函数损失权重
    ent_coef: float = 0.01  # 熵损失权重
    max_grad_norm: float = 0.5  # 梯度裁剪阈值
    
    # 优化器参数
    learning_rate: float = 2.5e-4  # 学习率
    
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


# ---------------------------
# 环境创建函数
# ---------------------------
def make_env(config: PPOConfig) -> Callable[[], gym.Env]:
    """创建环境的工厂函数"""
    def _thunk() -> gym.Env:
        # 创建基础环境
        env = gym_super_mario_bros.make("SuperMarioBros-1-1-v3")
        
        # 检查并包装 time_limit wrapper 内部的底层环境
        # gym.wrappers.time_limit 期望5个值，但底层环境返回4个值
        import gym.wrappers.time_limit as time_limit_module
        
        if hasattr(env, 'env') and isinstance(env, time_limit_module.TimeLimit):
            # 如果环境是 TimeLimit wrapper，包装它的底层环境
            class BaseCompatibilityWrapper(gym.Env):
                """底层兼容性包装器，确保返回5个值"""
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
                        if len(result) == 2:
                            return result
                        elif len(result) == 1:
                            return result[0], {}
                        else:
                            return result[0], result[1] if len(result) > 1 else {}
                    else:
                        return result, {}
                
                def step(self, action):
                    result = self.env.step(action)
                    # 确保返回5个值
                    if len(result) == 4:
                        obs, reward, done, info = result
                        truncated = bool(info.get('TimeLimit.truncated', False)) if done else False
                        terminated = bool(done) and not truncated
                        return obs, reward, terminated, truncated, info
                    elif len(result) == 5:
                        obs, reward, terminated, truncated, info = result
                        return obs, reward, bool(terminated), bool(truncated), info
                    else:
                        raise ValueError(f"Unexpected step result length: {len(result)}")
                
                def render(self):
                    return self.env.render()
                
                def close(self):
                    return self.env.close()
            
            # 包装 time_limit 的底层环境
            env.env = BaseCompatibilityWrapper(env.env)
        
        # 应用动作空间包装器（简化动作空间）
        env = JoypadSpace(env, SIMPLE_MOVEMENT)
        
        # 创建兼容性包装器，确保 JoypadSpace 被识别为 gymnasium.Env
        # 注意：需要确保观察空间和动作空间都是 gymnasium 类型
        class GymnasiumCompatibilityWrapper(gym.Env):
            """确保环境被识别为 gymnasium.Env"""
            def __init__(self, env):
                self.env = env
                
                # 转换观察空间为 gymnasium.Box 类型
                if not isinstance(env.observation_space, spaces.Box):
                    # 如果观察空间不是 Box，尝试获取实际的观察空间
                    obs_space = env.observation_space
                    if hasattr(obs_space, 'shape'):
                        # 创建一个 Box 空间
                        self.observation_space = spaces.Box(
                            low=0, 
                            high=255, 
                            shape=obs_space.shape, 
                            dtype=obs_space.dtype if hasattr(obs_space, 'dtype') else np.uint8
                        )
                    else:
                        self.observation_space = env.observation_space
                else:
                    self.observation_space = env.observation_space
                
                # 转换动作空间为 gymnasium.Discrete 类型
                # 检查是否是旧版 gym 的 Discrete 空间
                action_space = env.action_space
                if hasattr(action_space, '__class__'):
                    class_name = action_space.__class__.__name__
                    module_name = action_space.__class__.__module__
                    
                    # 如果是旧版 gym 的 Discrete，转换为 gymnasium 的 Discrete
                    if 'gym.spaces' in module_name or 'gymnasium.spaces' not in module_name:
                        if class_name == 'Discrete':
                            self.action_space = spaces.Discrete(action_space.n)
                        else:
                            self.action_space = action_space
                    else:
                        self.action_space = action_space
                else:
                    self.action_space = action_space
                
                self.metadata = getattr(env, 'metadata', {})
                self.render_mode = getattr(env, 'render_mode', None)
            
            def reset(self, seed=None, options=None):
                # 处理不同版本的 reset 返回值
                try:
                    if seed is not None:
                        result = self.env.reset(seed=seed)
                    else:
                        result = self.env.reset()
                except TypeError:
                    # 如果环境不支持 seed 参数
                    result = self.env.reset()
                
                # 确保返回 (obs, info) 元组
                if isinstance(result, tuple):
                    if len(result) == 2:
                        return result
                    elif len(result) == 1:
                        return result[0], {}
                    else:
                        return result[0], result[1] if len(result) > 1 else {}
                else:
                    # 如果只返回观察值，添加空的 info
                    return result, {}
            
            def step(self, action):
                try:
                    result = self.env.step(action)
                except ValueError as e:
                    # 如果内部环境返回4个值但被期望5个值，捕获并处理
                    # 这种情况不应该发生，但为了安全起见
                    raise e
                
                # 确保返回5个值（Gymnasium API）
                # 处理旧版 gym 返回4个值的情况
                if len(result) == 4:
                    obs, reward, done, info = result
                    # 检查是否是时间限制导致的终止
                    # 旧版 gym 的 TimeLimit wrapper 会在 info 中设置 'TimeLimit.truncated'
                    truncated = bool(info.get('TimeLimit.truncated', False)) if done else False
                    terminated = bool(done) and not truncated
                    return obs, reward, terminated, truncated, info
                elif len(result) == 5:
                    obs, reward, terminated, truncated, info = result
                    # 确保返回值是正确的类型（bool）
                    return obs, reward, bool(terminated), bool(truncated), info
                else:
                    raise ValueError(f"Unexpected step result length: {len(result)}, got: {result}")
            
            def render(self):
                return self.env.render()
            
            def close(self):
                return self.env.close()
        
        env = GymnasiumCompatibilityWrapper(env)
        
        # 应用 Gymnasium wrapper
        # 注意：RecordEpisodeStatistics 应该在图像处理之前应用
        env = RecordEpisodeStatistics(env)  # 记录episode统计信息
        
        # 确保观察空间是 Box 类型后再应用 GrayscaleObservation
        if isinstance(env.observation_space, spaces.Box):
            env = GrayscaleObservation(env, keep_dim=False)  # 转换为灰度图
        else:
            raise ValueError(f"观察空间类型不正确: {type(env.observation_space)}，期望 Box 类型")
        env = ResizeObservation(env, (config.frame_size, config.frame_size))  # 调整大小
        
        # 创建自定义归一化 wrapper（因为 TransformObservation API 在新版本中变化）
        class NormalizeObservation(ObservationWrapper):
            """将观察值归一化到 [0, 1]"""
            def __init__(self, env):
                super().__init__(env)
                # 更新观察空间
                if isinstance(env.observation_space, spaces.Box):
                    self.observation_space = spaces.Box(
                        low=0.0,
                        high=1.0,
                        shape=env.observation_space.shape,
                        dtype=np.float32
                    )
            
            def observation(self, obs):
                return obs.astype(np.float32) / 255.0
        
        env = NormalizeObservation(env)  # 归一化到[0,1]
        env = FrameStackObservation(env, stack_size=config.frame_stack)  # 帧堆叠
        
        return env
    
    return _thunk


# ---------------------------
# 神经网络模型
# ---------------------------
class MarioCNN(nn.Module):
    """用于处理Mario游戏图像的CNN网络"""
    
    def __init__(self, action_dim: int, frame_stack: int = 4):
        super().__init__()
        # 卷积层：处理图像特征
        self.conv = nn.Sequential(
            nn.Conv2d(frame_stack, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
        )
        # 策略头（输出动作概率）
        self.policy_head = nn.Linear(512, action_dim)
        # 价值头（输出状态价值）
        self.value_head = nn.Linear(512, 1)
    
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
# 训练函数
# ---------------------------
def train(config: PPOConfig) -> None:
    """主训练函数"""
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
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
    
    # 创建检查点目录
    os.makedirs(config.ckpt_dir, exist_ok=True)
    
    # 计算总更新次数
    total_updates = config.total_timesteps // (config.rollout_steps * config.n_envs)
    global_step = 0
    
    # 训练循环
    progress = tqdm(range(total_updates), desc="PPO Mario", ncols=120)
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
        if (update + 1) % config.save_interval == 0:
            ckpt_path = os.path.join(config.ckpt_dir, f"ppo_mario_{update+1}.pt")
            torch.save(
                {
                    "model_state_dict": agent.model.state_dict(),
                    "optimizer_state_dict": agent.optimizer.state_dict(),
                    "config": config,
                    "global_step": global_step,
                },
                ckpt_path,
            )
            print(f"\n检查点已保存: {ckpt_path}")
    
    envs.close()
    print("\n训练完成！")


if __name__ == "__main__":
    config = PPOConfig()
    train(config)

