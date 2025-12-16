import os
import glob
import time
import torch
import numpy as np
import gymnasium as gym
from gymnasium.wrappers import RecordVideo

# 导入训练脚本中的配置和类
# 确保 train_mario_ppo.py 在同一目录下
from train_mario_ppo import PPOConfig, MarioCNN, make_env

def find_latest_checkpoint(ckpt_dir="checkpoints"):
    """查找最新的检查点文件"""
    if not os.path.exists(ckpt_dir):
        raise FileNotFoundError(f"找不到检查点目录: {ckpt_dir}")
    
    files = glob.glob(os.path.join(ckpt_dir, "*.pt"))
    if not files:
        raise FileNotFoundError(f"在 {ckpt_dir} 中找不到 .pt 文件")
    
    # 按修改时间排序，取最新的
    latest_file = max(files, key=os.path.getmtime)
    print(f"找到最新检查点: {latest_file}")
    return latest_file

def play(checkpoint_path=None, record_video=False):
    # 1. 加载配置
    config = PPOConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 2. 创建环境
    # 注意：必须使用与训练完全相同的 make_env 工厂函数
    # 以确保 Observation 的预处理（灰度、大小、堆叠）一致
    env_factory = make_env(config)
    env = env_factory()
    
    # 如果需要录制视频
    if record_video:
        video_folder = "videos"
        os.makedirs(video_folder, exist_ok=True)
        env = RecordVideo(env, video_folder, episode_trigger=lambda x: True)

    # 3. 初始化模型
    # 获取动作空间维度 (Simple Movement 通常是 7)
    action_dim = env.action_space.n
    model = MarioCNN(action_dim, config.frame_stack).to(device)

    # 4. 加载权重
    if checkpoint_path is None:
        checkpoint_path = find_latest_checkpoint(config.ckpt_dir)
    
    print(f"正在加载模型: {checkpoint_path} ...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 处理两种可能的保存格式
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        global_step = checkpoint.get("global_step", "?")
        print(f"模型加载成功 (训练步数: {global_step})")
    else:
        model.load_state_dict(checkpoint)
        print("模型加载成功 (直接权重格式)")
    
    model.eval() # 设置为评估模式

    # 5. 游戏循环
    try:
        obs, _ = env.reset()
        done = False
        total_reward = 0
        
        print("\n=== 开始游戏 ===")
        print("按 Ctrl+C 停止")
        
        while not done:
            # 渲染画面
            env.render()
            
            # 预处理观察值
            # 训练时使用的是 (batch, stack, h, w)，这里单环境需要增加 batch 维度
            obs_tensor = torch.tensor(obs, device=device).unsqueeze(0)
            
            with torch.no_grad():
                logits, _ = model(obs_tensor)
                # 评估时通常使用贪婪策略 (argmax) 选择概率最大的动作
                # 也可以使用 Categorical(logits=logits).sample() 来保留随机性
                action = torch.argmax(logits, dim=1).item()
            
            # 执行动作
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            
            #稍微控制一下帧率，否则可能跑太快
            time.sleep(0.01) 

        print(f"游戏结束! 总得分: {total_reward}")
        
    except KeyboardInterrupt:
        print("\n手动停止")
    finally:
        env.close()
        print("环境已关闭")

if __name__ == "__main__":
    # 选项 1: 自动加载最新的
    play()
    
    # 选项 2: 指定具体文件
    # play(checkpoint_path="checkpoints/ppo_mario_100.pt")
    
    # 选项 3: 录制视频
    # play(record_video=True)