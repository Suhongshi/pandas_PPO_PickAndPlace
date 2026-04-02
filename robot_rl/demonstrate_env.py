import pybullet as p
import pybullet_data
import time
import numpy as np
import random
from env import PickandPlaceEnv  # 修改为实际路径
from stable_baselines3 import PPO
import torch.nn as nn
from stable_baselines3.common.monitor import Monitor
import time
import random
from env import PickAndPlaceEnv2
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.evaluation import evaluate_policy


def test_env(env, num_steps=1000, render=True):
    """
    测试环境的简单循环
    :param env: 环境实例
    :param num_steps: 最大步数
    :param render: 是否渲染（仅当环境支持时有效）
    """
    print("=" * 50)
    print("开始测试环境...")
    print(f"动作空间: {env.action_space}")
    print(f"观察空间: {env.observation_space}")
    print("=" * 50)

    obs, info = env.reset(None)
    time.sleep(3)  # Gymnasium 的 reset 返回 (obs, info)
    print(f"初始观测形状: {obs.shape if hasattr(obs, 'shape') else '非数组'}")
    print(f"初始观测样本: {obs[:5]} ...")  # 只打印前几个值
    # print("-----------------------------")
    # print(f"关节下限{env.joint_lower}")
    # print("-----------------------------")
    # print(f"关节下限{env.joint_upper}")
    episode_reward = 0
    for step in range(num_steps):
        # 随机采样动作
        action = env.action_space.sample()

        # 执行一步

        obs, reward, terminated, truncated, info = env.steps(action)
        done = terminated or truncated

        episode_reward += reward

        # 可选：添加小延时，以便观察 GUI 中的运动（如果 render=True）
        if render:
            time.sleep(1 / 24)  # 与 PyBullet 的仿真步长匹配

        # 每隔一定步数打印信息
        if step % 100 == 0:
            print(f"Step {step}: reward={reward:.4f}, terminated={terminated}, truncated={truncated}, info={info}")
            print(f"关节4的位置{obs}")
            print("--------------------")
            print(f"关节4的动作{action}")

        # 如果回合结束，重置环境
        if done:
            print(f"回合结束! 总奖励: {episode_reward:.2f}, 步数: {step + 1}")
            obs, info = env.reset()
            episode_reward = 0

    print("测试完成，关闭环境...")
    env.close()


if __name__ == "__main__":
    # 创建环境实例（传入渲染参数，True 表示显示 GUI）
    # 如果你的环境类需要其他参数，请在此传入
    env = DummyVecEnv([lambda: PickAndPlaceEnv2(render=True)])

    vec_env = VecNormalize.load("vec_normalize_env7.pkl", env)
    vec_env.norm_obs_keys = ["observation",  "destination"]
    vec_env.norm_obs = True
    vec_env.norm_reward = True
    vec_env.training = False  # 关键：告诉归一化层不再更新统计量
    vec_env.norm_reward = False  # 演示时通常关闭奖励归一化
    model = PPO.load("ppo_model7.zip", env=vec_env)
    # Monitor(vec_env)

    # env=PickAndPlaceEnv2()

    mean_reward, std_reward = evaluate_policy(model, vec_env, n_eval_episodes=10, render=True)
    print(f"平均奖励: {mean_reward:.2f} ± {std_reward:.2f}")
    # 运行测试
    # test_env(env, num_steps=2000, render=True)
