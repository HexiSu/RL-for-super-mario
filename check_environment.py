#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""环境检查脚本 - 验证所有依赖是否正确安装并兼容"""

import sys
import io

# 修复Windows控制台编码问题
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')


def check_python_version():
    """检查Python版本"""
    version = sys.version_info
    print(f"Python 版本: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 12:
        print("[警告] Python 3.12+ 可能导致 nes-py 兼容性问题")
        print("       强烈建议使用 Python 3.10 或 3.11")
        return False
    elif version.major == 3 and version.minor >= 10:
        print("[OK] Python 版本符合要求")
        return True
    else:
        print("[错误] Python 版本过低，需要 Python 3.10+")
        return False


def check_imports():
    """检查必要的库导入"""
    imports = {
        "torch": "PyTorch",
        "gymnasium": "Gymnasium (Gym的替代品)",
        "gym_super_mario_bros": "Gym Super Mario Bros",
        "nes_py": "NES-Py",
        "numpy": "NumPy",
        "tqdm": "tqdm",
        "cv2": "OpenCV",
    }
    
    results = {}
    for module, name in imports.items():
        try:
            __import__(module)
            print(f"[OK] {name} ({module}) - 已安装")
            results[module] = True
        except ImportError as e:
            print(f"[错误] {name} ({module}) - 未安装或导入失败: {e}")
            results[module] = False
    
    return all(results.values())


def check_gym_mario():
    """检查Gym Mario环境是否可以创建"""
    try:
        import gym_super_mario_bros
        from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
        from nes_py.wrappers import JoypadSpace
        
        # 创建环境
        env = gym_super_mario_bros.make("SuperMarioBros-1-1-v3")
        env = JoypadSpace(env, SIMPLE_MOVEMENT)
        
        # 处理不同版本的 reset() 返回值
        reset_result = env.reset()
        if isinstance(reset_result, tuple):
            obs, info = reset_result
        else:
            obs = reset_result
            info = {}
        
        print(f"[OK] Gym Mario 环境创建成功")
        print(f"     观察空间形状: {obs.shape}")
        print(f"     动作空间大小: {env.action_space.n}")
        env.close()
        return True
    except Exception as e:
        print(f"[错误] Gym Mario 环境创建失败: {e}")
        print(f"       错误类型: {type(e).__name__}")
        return False


def check_torch():
    """检查PyTorch和CUDA"""
    try:
        import torch
        print(f"[OK] PyTorch 版本: {torch.__version__}")
        
        if torch.cuda.is_available():
            print(f"[OK] CUDA 可用，设备数量: {torch.cuda.device_count()}")
            print(f"     当前设备: {torch.cuda.get_device_name(0)}")
            print(f"     GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        else:
            print("[警告] CUDA 不可用，将使用 CPU（训练速度较慢）")
            print("       建议安装 CUDA 版本的 PyTorch 以加速训练")
        return True
    except Exception as e:
        print(f"[错误] PyTorch 检查失败: {e}")
        return False


def main():
    print("=" * 70)
    print("环境检查开始")
    print("=" * 70)
    print()
    
    checks = [
        ("Python 版本", check_python_version),
        ("库导入", check_imports),
        ("PyTorch", check_torch),
        ("Gym Mario 环境", check_gym_mario),
    ]
    
    results = []
    for name, check_func in checks:
        print(f"\n[{name}]")
        print("-" * 70)
        result = check_func()
        results.append(result)
        print()
    
    print("=" * 70)
    print("检查结果汇总")
    print("=" * 70)
    
    all_passed = all(results)
    if all_passed:
        print("\n[OK] 所有检查通过！可以开始训练了。")
        print("\n运行训练命令:")
        print("  python train_mario_ppo.py")
    else:
        print("\n[错误] 部分检查未通过，请根据上述提示修复问题。")
        print("\n常见解决方案:")
        print("1. Python 版本问题: conda create -n mario_rl python=3.11")
        print("2. 依赖未安装: pip install -r requirements.txt")
        print("3. nes-py 编译问题: conda install -c conda-forge nes-py")
        print("4. CUDA 问题: 访问 https://pytorch.org/ 安装 CUDA 版本的 PyTorch")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())

