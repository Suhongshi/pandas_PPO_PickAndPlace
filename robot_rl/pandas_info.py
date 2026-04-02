# SCUT: Su
# Time:23/3/2026  下午 7:00
import time

import pybullet as p
import pybullet_data
import random
import numpy as np
import env
from env import PickAndPlaceEnv2
# env = PickAndPlaceEnv2(render=False)
# print(type(env.steps))   # 应该输出 <class 'method'>，如果输出 <class 'int'> 则说明被覆盖了
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
# panda_id = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
# # 遍历并打印每个关节的信息

p.setGravity(0, 0, -9.81)
netrual_positions = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04]

p.resetDebugVisualizerCamera(cameraDistance=1.5,
                                     cameraYaw=50,
                                     cameraPitch=-30,
                                     cameraTargetPosition=[0.3, 0, 0.2])
        # 重新加载模型
plane_id = p.loadURDF("plane.urdf")
panda_id = p.loadURDF("franka_panda/panda.urdf", [0, 0, 0], useFixedBase=True)
        # self.table_id = p.loadURDF("table/table.urdf", [0.5, 0, 0], globalScaling=0.9)
x = random.uniform(0.10, 0.55)
y = random.uniform(-0.4, 0.55)
cube_pos = [0.25, 0.25, 0.1]
cube_id = p.loadURDF("cube.urdf", cube_pos, globalScaling=0.05)

        # 重新获取关节ID
joint_indices = [0, 1, 2, 3, 4, 5, 6]

leftfinger_id = 9
rightfinger_id = 10


for i, idx in enumerate(joint_indices):
    p.resetJointState(panda_id, idx, netrual_positions[i])

target_ee_pos=np.array([0.25, 0.25, 0.07])
joint_positions = p.calculateInverseKinematics(
            panda_id, 11, target_ee_pos, targetOrientation=np.array([1.0, 0.0, 0.0, 0.0]),
            lowerLimits=[-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
            upperLimits=[2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
            jointRanges=[5.8, 3.5, 5.8, 3.0, 5.8, 3.8, 5.8],
            restPoses=[0, -0.4, 0, -2.5, 0, 2.0, 0.8]
        )


        # 应用关节位置控制
for i, idx in enumerate(joint_indices):
    p.setJointMotorControl2(panda_id, idx, p.POSITION_CONTROL,
                                    targetPosition=joint_positions[i],
                                    force=200, maxVelocity=1.0)
    p.stepSimulation()
    # time.sleep(0.05)
    p.setTimeStep(0.05)
time.sleep(5)