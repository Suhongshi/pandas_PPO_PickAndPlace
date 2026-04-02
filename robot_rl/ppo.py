# SCUT: Su
# Time:17/3/2026  下午 5:29
from stable_baselines3 import PPO
import torch.nn as nn

import time
import random
from env import PickAndPlaceEnv2
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

env = DummyVecEnv([lambda: PickAndPlaceEnv2(render=False)])  # 必须向量化
# vec_env = VecNormalize.load("vec_normalize_env5.pkl", env)


vec_env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.,
                       norm_obs_keys=["observation", "destination"])
#
model = PPO(
    'MultiInputPolicy',
    vec_env,
    learning_rate=6e-4,  # 增大学习率
    n_steps=4096,  # 增加步数
    batch_size=256,  # 相应调整 batch_size
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.4,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    verbose=1,
    policy_kwargs={
        'net_arch': [dict(pi=[64, 64], vf=[64, 64])],
        'activation_fn': nn.Tanh,  # 可尝试 Tanh
        'ortho_init': True,
    },
    device='cpu'
)
# model = PPO.load("ppo_model5.zip")
# model.set_env(vec_env)
model.learn(
    total_timesteps=3e5,
)
model.save("ppo_model7.zip")
# env_save = VecNormalize.load("vec_normalize_statistics.pkl", env)
vec_env.save("vec_normalize_env7.pkl")  # 保存统计量
# 演示加载时
# env = VecNormalize.load("vec_normalize_statistics.pkl", env)
# env.training = False # 关键：告诉归一化层不再更新统计量
# env.norm_reward = False # 演示时通常关闭奖励归一化
