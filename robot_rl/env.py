# SCUT: Su
# Time:16/3/2026  上午 9:39
import time

import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding
import numpy as np
import random
import pybullet as p
import pybullet_data


class PickandPlaceEnv(gym.Env):
    def __init__(self, render=None):
        super().__init__()
        p.connect(p.GUI) if render else p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # 将机械臂的关节设置到一个初始角度（例如稍微抬起，避免与物体碰撞）
        # 这里我们设置所有关节为0，但实际Panda的初始状态可能有特定要求
        # 可以先获取关节信息，然后设定关节位置

        # # Panda机械臂的可控制关节索引（臂7个 + 夹爪2个）
        # joint_active_ids = [0, 1, 2, 3, 4, 5, 6, 9, 10]  # [citation:3]
        #
        # # 设置目标位置（例如：让机械臂回到中立位）
        # netrual_positions = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04]  # 示例值
        #
        # # 应用位置控制
        # p.setJointMotorControlArray(panda_id,
        #                             joint_active_ids,
        #                             p.POSITION_CONTROL,
        #                             targetPositions=netrual_positions)

        # num_joints = p.getNumJoints(panda_id)
        # for joint_index in range(num_joints):
        #     # 获取关节信息，检查是否为可动关节
        #     joint_info = p.getJointInfo(panda_id, joint_index)
        #     joint_type = joint_info[2]
        #     if joint_type == p.JOINT_REVOLUTE or joint_type == p.JOINT_PRISMATIC:
        #         # 设置关节目标位置为0（注意：这里只是复位到零位）
        #         p.resetJointState(panda_id, joint_index, )

        # 加载一些物体（放在地面或机械臂周围）

        self.reset(None)
        self.step_counter = 0
        self.num_step = 9e3
        self.render = render
        self.action_space = spaces.Box(low=-1, high=1, shape=(3,),
                                       dtype=np.float32)
        self.observation_space = spaces.Box(low=-10, high=10, shape=(9,), dtype=np.float32)

    def reset(self, seed=None, option="fixed"):
        super().reset(seed=seed)
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)
        # 加载地面
        self.plane_id = p.loadURDF("plane.urdf")
        self.step_counter = 0
        # 加载 Panda 机械臂
        # 设置机械臂的初始位置（抬高一点，避免与地面穿插）
        start_pos = [0, 0, 0]  # x, y, z
        start_ori = p.getQuaternionFromEuler([0, 0, 0])  # 无旋转
        self.panda_id = p.loadURDF("franka_panda/panda.urdf", start_pos, start_ori, useFixedBase=True)

        L, W, H, T = 0.2, 0.15, 0.1, 0.0125

        def create_plate(half_extents, pos, color):
            box_position = [0.6, 0.5, 0]
            col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
            vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
            body_id = p.createMultiBody(baseMass=0,
                                        baseCollisionShapeIndex=col_id,
                                        baseVisualShapeIndex=vis_id,
                                        basePosition=[box_position[i] + pos[i] for i in range(3)])
            return body_id

        # 底板（厚度 T，长宽对应内空，位置在 z = T/2）
        create_plate([L / 2, W / 2, T / 2], [0, 0, T / 2], [0.6, 0.8, 1, 1])

        # 前板（沿 Y 正向）
        create_plate([L / 2, T / 2, H / 2], [0, W / 2, H / 2 + T / 2], [0.6, 0.8, 1, 1])
        # 后板（沿 Y 负向）
        create_plate([L / 2, T / 2, H / 2], [0, -W / 2, H / 2 + T / 2], [0.6, 0.8, 1, 1])
        # 左板（沿 X 负向）
        create_plate([T / 2, W / 2, H / 2], [-L / 2, 0, H / 2 + T / 2], [0.6, 0.8, 1, 1])
        # 右板（沿 X 正向）
        create_plate([T / 2, W / 2, H / 2], [L / 2, 0, H / 2 + T / 2], [0.6, 0.8, 1, 1])

        # 1. 加载一个立方体
        scale_factor = 0.05
        x = random.uniform(0.10, 0.55)
        y = random.uniform(-0.4, 0.55)
        cube_pos = [x, y, 0.1]  # 放在地面稍上方
        cube_ori = p.getQuaternionFromEuler([0, 0, 0])
        self.cube_id = p.loadURDF("cube.urdf", cube_pos, cube_ori, globalScaling=scale_factor)

        # 2. 加载一个球体
        sphere_pos = [0.5, -0.3, 0.05]
        sphere_ori = p.getQuaternionFromEuler([0, 0, 0])
        self.sphere_id = p.loadURDF("sphere_small.urdf", sphere_pos, sphere_ori)
        # 手指关节坐标
        self.leftfinger_id = p.getJointInfo(self.panda_id, 9)[0]
        self.rightfinger_id = p.getJointInfo(self.panda_id, 10)[0]
        # print(f"left_finger_joint_id{self.leftfinger_id},else {self.rightfinger_id}")

        # 调整相机视角，看向机械臂工作区域
        p.resetDebugVisualizerCamera(cameraDistance=1.5,
                                     cameraYaw=50,
                                     cameraPitch=-30,
                                     cameraTargetPosition=[0.3, 0, 0.2])
        # Panda机械臂的可控制关节索引（臂7个 + 夹爪2个）
        self.joint_active_ids = [0, 1, 2, 3, 4, 5, 6, 9, 10]  # [citation:3]

        # 设置目标位置（例如：让机械臂回到中立位）
        self.joint_forces = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 120.0, 120.0, 170.0, 170.0])
        self.netrual_positions = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04]  # 示例值
        self._read_joint_limits()
        init_action = self.np_random.uniform(low=self.joint_lower, high=self.joint_upper)
        # # 应用位置控制
        # p.setJointMotorControlArray(self.panda_id,
        #                             self.joint_active_ids,
        #                             p.POSITION_CONTROL,
        #                             targetPositions=netrual_positions if option == "fixed" else init_action)

        for idx, joint_id in enumerate(self.joint_active_ids):
            p.resetJointState(self.panda_id, joint_id,
                              self.netrual_positions[idx] if option == "fixed" else init_action[idx])
        p.stepSimulation()
        obs = self.observation()
        return obs, {}

    def ee_inverse_joints_angles(self, displace: np.ndarray):
        # displace[-1] = np.max((0, displace[-1]))
        target_position = displace * 0.05 + np.array(p.getLinkState(self.panda_id, 11)[0])
        target_position[-1] = np.max((0.03, target_position[-1]))
        target_joints_angle = p.calculateInverseKinematics(self.panda_id, 11, targetPosition=target_position,
                                                           targetOrientation=np.array([1.0, 0.0, 0.0, 0.0]))
        return target_joints_angle

    def _read_joint_limits(self):
        """获取所有可动关节的索引和限位"""
        # self.controllable_joints = []
        self.joint_lower = []
        self.joint_upper = []
        # num_joints = p.getNumJoints(self.panda_id)
        for i, key in enumerate(self.joint_active_ids):
            info = p.getJointInfo(self.panda_id, key)
            joint_type = info[2]
            if joint_type in [p.JOINT_REVOLUTE, p.JOINT_PRISMATIC]:
                # self.controllable_joints.append(key)
                self.joint_lower.append(info[8])
                self.joint_upper.append(info[9])
        self.action_limit = [abs(self.joint_upper[i]) if abs(self.joint_lower[i]) <= abs(self.joint_upper[i]) else abs(
            self.joint_lower[i])
                             for i in range(len(self.joint_active_ids))]

    def threshold(self, actions: np.ndarray):
        def clamp(n, minn, maxn):
            return max(min(maxn, n), minn)

        for i, key in enumerate(self.joint_active_ids):
            joint_pose = p.getJointState(self.panda_id, key)[0]
            actions[i] = clamp(actions[i] + joint_pose, self.joint_lower[i], self.joint_upper[i])

    def step(self, displace: np.ndarray):
        target_joints_angles = self.ee_inverse_joints_angles(displace)

        # self.threshold(actions)
        # actions = np.clip(actions, self.action_space.low, self.action_space.high)
        self.step_counter += 1
        #
        # obs_0 = self.observation()
        # cube_pose = p.getBasePositionAndOrientation(self.cube_id)
        # distance = np.sqrt(np.square(obs_0[18:21] - np.array(cube_pose[0])).sum())

        p.setJointMotorControlArray(self.panda_id,
                                    self.joint_active_ids,
                                    p.POSITION_CONTROL,
                                    targetPositions=target_joints_angles)

        p.stepSimulation()
        # if self.render:
        #     time.sleep(0.1)

        obs = self.observation()
        reward = self.reward(obs)
        terminated, truncated = self.is_done(obs)

        return obs, reward, terminated, truncated, {}

    def observation(self):
        # self.joints_info = p.getJointStates(self.panda_id, self.joint_active_ids)  # 7+2=9个活动关节的信息
        # # joints的位置和速度9*2=18
        # obs = [self.joints_info[i][j] for j in range(2) for i in range(len(self.joint_active_ids))]
        # # 获取末端夹爪的位置和速度信息3+3=6
        self.claw_info = p.getLinkState(self.panda_id, 11, computeLinkVelocity=True)
        # if self.step_counter==500:
        #     print(f"claw_info{self.claw_info}")
        obs = self.claw_info[0]
        # if self.step_counter == 500:
        #     print(f"夹爪坐标{obs}")
        obs += self.claw_info[6]
        # if self.step_counter == 500:
        #     print(f"夹爪坐标及速度{obs}")

        # # obs->24
        cube_pose = p.getBasePositionAndOrientation(self.cube_id)  # sphere

        obs += cube_pose[0]  # obs->9
        # if self.step_counter == 500:
        #     print(f"夹爪坐标,速度及方块坐标{obs}")
        # # # obs->27
        return np.array(obs)

    def reward(self, obs: np.ndarray):
        # joint_torque = np.array([state[3] for state in p.getJointStates(self.panda_id, self.joint_active_ids)])
        #
        # # velocity smooth
        # joint_vels = obs[9:18]
        # smoothness_penalty = -0.01 * np.square(joint_vels).mean()
        #
        # # electricity
        # elec_penalty = -0.02 * np.square(joint_torque).mean()
        # distance reward

        cube_pose = p.getBasePositionAndOrientation(self.cube_id)

        distance = np.linalg.norm(obs[0:3] - np.array(cube_pose[0]), axis=-1)
        if distance <= 0.05:
            distance_reward = 1

        else:
            # distance_reward=2-distance
            # else:
            #     # distance_reward = 60 * (distance_0 - distance)
            distance_reward = - distance

        if self.step_counter == 5e3:
            print(f"方块位置{cube_pose[0], type(cube_pose[0])},夹爪位置{obs[0:3]}, distance_reward:{distance_reward}")
        reward = distance_reward

        return reward

    def is_done(self, obs):
        cube_pose = p.getBasePositionAndOrientation(self.cube_id)
        distance = np.sqrt(np.square(np.array(obs[0:3]) - np.array(cube_pose[0])).sum())
        if distance < 0.05:
            return True, False
        elif self.step_counter >= self.num_step:
            return False, True
        else:
            return False, False



class PickAndPlaceEnv2(gym.Env):
    """三阶段机械臂抓取环境：
       阶段1 (approach) : 末端执行器移动到物体正上方
       阶段2 (remove)  : 将物体搬运到目标点
    """

    def __init__(self, render=False):
        super().__init__()
        self.render_mode = render

        # 连接 PyBullet
        if render:
            self.client = p.connect(p.GUI)
        else:
            self.client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        # p.setTimeStep(1.0 / 240.0)   # 仿真步长

        # 加载模型
        self.plane_id = p.loadURDF("plane.urdf")
        self.panda_id = p.loadURDF("franka_panda/panda.urdf", [0, 0, 0], useFixedBase=True)
        # self.table_id = p.loadURDF("table/table.urdf", [0.5, 0, 0], globalScaling=0.9)

        # 物体（立方体）
        x = random.uniform(0.10, 0.55)
        y = random.uniform(-0.4, 0.55)
        cube_pos = [0.25, 0.25, 0.1]
        self.cube_id = p.loadURDF("cube.urdf", cube_pos, globalScaling=0.05)
        p.changeDynamics(self.cube_id, -1, lateralFriction=0.9, spinningFriction=0.6, rollingFriction=0.01, mass=0.5)
        # 获取关节索引
        self.joint_indices = [0, 1, 2, 3, 4, 5, 6]

        self.leftfinger_id = 9
        self.rightfinger_id = 10
        self.finger_joint_ids = [self.leftfinger_id, self.rightfinger_id]

        # 设置初始关节位置
        self.netrual_positions = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04]
        # init_joint_positions = [0.0, -0.4, 0.0, -2.5, 0.0, 2.0, 0.8]   # 合适的初始姿态
        for i, idx in enumerate(self.joint_indices):
            p.resetJointState(self.panda_id, idx, self.netrual_positions[i])

        # 夹爪初始张开
        p.resetJointState(self.panda_id, self.leftfinger_id, 0.04)
        p.resetJointState(self.panda_id, self.rightfinger_id, 0.04)
        p.resetDebugVisualizerCamera(cameraDistance=1.5,
                                     cameraYaw=50,
                                     cameraPitch=-30,
                                     cameraTargetPosition=[0.3, 0, 0.2])
        # 目标点
        self.destination = np.array([0.6, 0.6, 0.2])  # 桌面上的目标位置

        # 阶段标志
        self.period = {"approach": 0, "grasp": 0, "remove": 0}
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # 观察空间
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-10.0, 10.0, shape=(3,), dtype=np.float32),  # ee_pos(3)-cube_upper(3)
            "approach": spaces.Discrete(2),
            "remove": spaces.Discrete(2),
            "destination": spaces.Box(-10.0, 10.0, shape=(3,), dtype=np.float32)
        })

        # 控制参数
        self.max_delta_pos = 0.1  # 单步最大位置变化 (m)
        self.max_delta_finger = 0.05  # 单步最大手指角度变化 (rad)
        self.approach_threshold_xy = 0.015  # 接近阶段xy平面距离阈值
        self.approach_threshold_z = 0.08  # 接近阶段z方向高度阈值（末端高于物体顶部）
        self.grasp_distance_threshold = 0.03  # 抓取时夹爪中心到物体中心的距离阈值
        self.place_threshold = 0.15  # 放置成功距离阈值

        # 辅助变量：记录手指初始张开角度（用于抓取时先张开）
        self.finger_open_angle = 0.04
        self.finger_close_angle = 0.01

        self.num_steps = 60
        self.steps = 0

    def _get_ee_info(self):
        """获取末端执行器 (link11) 的位置和速度"""
        link_state = p.getLinkState(self.panda_id, 11, computeLinkVelocity=True)
        ee_pos = np.array(link_state[0])
        ee_vel = np.array(link_state[6])
        return ee_pos, ee_vel

    def _get_cube_info(self):
        """获取物体中心及上方点"""
        aabb_min, aabb_max = p.getAABB(self.cube_id)
        cube_center = (np.array(aabb_min) + np.array(aabb_max)) / 2
        cube_upper = cube_center + np.array([0, 0, 0.05])  # 上方0.05m
        return cube_center, cube_upper

    def _get_finger_info(self):
        """获取左右手指位置和手指关节角度"""
        left_pos = np.array(p.getLinkState(self.panda_id, self.leftfinger_id)[0])
        right_pos = np.array(p.getLinkState(self.panda_id, self.rightfinger_id)[0])
        # 取任意一个手指关节角度（两者相同）
        finger_angle = p.getJointState(self.panda_id, self.leftfinger_id)[0]
        return left_pos, right_pos, finger_angle

    def _is_above_object(self, ee_pos, cube_center, upper=0.04):
        """检查末端是否在物体正上方且足够接近（用于接近阶段完成）"""
        xy_dist = abs(np.linalg.norm(ee_pos[:2] - cube_center[:2]))
        z_diff = ee_pos[2] - (cube_center[2] + upper)  # 高于物体顶部0.05m
        return (xy_dist < self.approach_threshold_xy) and (z_diff < 0.01) and (z_diff > -0.01)

    def gripper_close(self):
        grip_value = self.finger_open_angle
        for finger_id in self.finger_joint_ids:
            p.setJointMotorControl2(self.panda_id, finger_id, p.POSITION_CONTROL,
                                    targetPosition=grip_value,
                                    force=50, maxVelocity=0.5)
            for _ in range(50):
                p.stepSimulation()

        j = 1
        ee_pos = self.upper
        cube_center, _ = self._get_cube_info()
        while True:

            j += 1
            intermediate_z = ee_pos[2] + (cube_center[2] - ee_pos[2]) * j / 20
            lift_pos = np.array([ee_pos[0], ee_pos[1], intermediate_z])
            # self.robot.move_arm_ik(lift_pos, eef_orientation)
            joint_positions = p.calculateInverseKinematics(
                self.panda_id, 11, lift_pos, targetOrientation=np.array([1.0, 0.0, 0.0, 0.0]),
                lowerLimits=[-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
                upperLimits=[2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
                jointRanges=[5.8, 3.5, 5.8, 3.0, 5.8, 3.8, 5.8],
                restPoses=[0, -0.4, 0, -2.5, 0, 2.0, 0.8]
            )
            # 应用关节位置控制
            for i, idx in enumerate(self.joint_indices):
                p.setJointMotorControl2(self.panda_id, idx, p.POSITION_CONTROL,
                                        targetPosition=joint_positions[i],
                                        force=200, maxVelocity=1.0)
                for _ in range(50):
                    p.stepSimulation()
            ee_present_pos, _ = self._get_ee_info()
            cube, _ = self._get_cube_info()
            print(f"i:{j}, ee_prensent{ee_present_pos}, init_cube_center:{cube_center}, cube_present{cube}")
            if np.linalg.norm(ee_present_pos - cube) <= 0.02:
                break
            if j == 29:
                break

        while True:
            contact_point = p.getContactPoints(bodyA=self.panda_id)

            force = {}
            if len(contact_point) > 0:
                for i in contact_point:
                    link_index = i[2]
                    if force.get(link_index) is None:
                        force[link_index] = {9: 0, 10: 0}
                    if i[3] == 9:
                        if i[9] > force[link_index][9]:
                            force[link_index][9] = i[9]
                    elif i[3] == 10:
                        if i[9] > force[link_index][10]:
                            force[link_index][10] = i[9]

            #  Stop immediately when force is detected
            for link_index in force:
                if force[link_index][9] > 3 and force[link_index][10] > 3:
                    print(
                        f"[Grasped] Link {link_index}: joint 17 = {force[link_index][9]:.2f}, joint 12 = {force[link_index][10]:.2f}")
                    return True

            #  Print current force status (for debugging)
            for link_index in force:
                for joint in [9, 10]:
                    if force[link_index][joint] > 0:
                        print(f"Link {link_index}, joint {joint} force: {force[link_index][joint]:.2f}")

            if grip_value <= self.finger_close_angle + 0.005:  # Already fully closed
                break

            grip_value -= 0.001
            for finger_id in self.finger_joint_ids:
                p.setJointMotorControl2(self.panda_id, finger_id, p.POSITION_CONTROL,
                                        targetPosition=grip_value,
                                        force=50, maxVelocity=0.5)
                for _ in range(50):
                    p.stepSimulation()

        self.period["approach"] = 0
        return False

    def open_claw(self):
        grip_value = p.getJointState(self.panda_id, self.finger_joint_ids[0])[1]
        grip_value = np.array(grip_value)
        while True:
            grip_value += 0.002

            for finger_id in self.finger_joint_ids:
                p.setJointMotorControl2(self.panda_id, finger_id, p.POSITION_CONTROL,
                                        targetPosition=grip_value,
                                        force=50, maxVelocity=0.5)
                for _ in range(50):
                    p.stepSimulation()
            if grip_value >= self.finger_close_angle - 0.005:  # Already fully closed
                break

    def lift_object_slowly(self, start_pos, end_z,
                           steps=30, sim_steps_per_move=25, render=False):
        """
        Faster smooth lifting
        """
        for i in range(steps):
            intermediate_z = start_pos[2] + (end_z - start_pos[2]) * (i + 1) / steps
            lift_pos = np.array([start_pos[0], start_pos[1], intermediate_z])
            # self.robot.move_arm_ik(lift_pos, eef_orientation)
            joint_positions = p.calculateInverseKinematics(
                self.panda_id, 11, lift_pos, targetOrientation=np.array([1.0, 0.0, 0.0, 0.0]),
                lowerLimits=[-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
                upperLimits=[2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
                jointRanges=[5.8, 3.5, 5.8, 3.0, 5.8, 3.8, 5.8],
                restPoses=[0, -0.4, 0, -2.5, 0, 2.0, 0.8]
            )

            # 应用关节位置控制
            for i, idx in enumerate(self.joint_indices):
                p.setJointMotorControl2(self.panda_id, idx, p.POSITION_CONTROL,
                                        targetPosition=joint_positions[i],
                                        force=200, maxVelocity=1.0)
                for _ in range(sim_steps_per_move):
                    p.stepSimulation()
                    if render:
                        time.sleep(0.005)

    def _apply_action(self, action):
        """根据动作控制机械臂和夹爪"""
        # 动作缩放
        delta_pos = action * self.max_delta_pos

        # 获取当前末端位置
        ee_pos, _ = self._get_ee_info()

        target_ee_pos = ee_pos + delta_pos
        target_ee_pos[-1] = max(0.01, target_ee_pos[-1])

        if self.period["approach"] == 1 and self.period["grasp"] == 0:

            success = self.gripper_close()

            if success:
                print("Grasp successful!")
                time.sleep(0.5)
                self.lift_object_slowly(
                    start_pos=np.array([self.upper[0], self.upper[1], 0.8]),
                    end_z=0.6, render=self.render_mode
                )
                p.addUserDebugText(f"Success Pick", textColorRGB=[0, 0, 255], textPosition=[0.5, -1.1, 0.9],
                                   textSize=2, lifeTime=1)
                self.period["grasp"] = 1

            else:
                print("Grasp failed.")

        # 强制固定上方
        joint_positions = p.calculateInverseKinematics(
            self.panda_id, 11, target_ee_pos, targetOrientation=np.array([1.0, 0.0, 0.0, 0.0]),
            lowerLimits=[-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
            upperLimits=[2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
            jointRanges=[5.8, 3.5, 5.8, 3.0, 5.8, 3.8, 5.8],
            restPoses=[0, -0.4, 0, -2.5, 0, 2.0, 0.8]
        )

        # 应用关节位置控制
        for i, idx in enumerate(self.joint_indices):
            p.setJointMotorControl2(self.panda_id, idx, p.POSITION_CONTROL,
                                    targetPosition=joint_positions[i],
                                    force=200, maxVelocity=1.0)
            for _ in range(10):
                p.stepSimulation()
        # 步进仿真

        p.stepSimulation()

    def _compute_reward(self):
        """根据当前阶段和物理状态计算奖励，并更新阶段标志"""
        reward = 0.0
        # 获取当前状态
        ee_pos, _ = self._get_ee_info()
        cube_center, cube_upper = self._get_cube_info()
        left_pos, right_pos, finger_angle = self._get_finger_info()
        claw_center = (left_pos + right_pos) / 2
        # 末期检查点
        if self.steps == 50:
            print(f"ee_pos:{ee_pos},claw_center{claw_center},cube_center{cube_center},cube_upper{cube_upper}")
        # 阶段1: approach (靠近)
        if self.period["approach"] == 0:
            # 接近奖励：负距离惩罚
            dist_to_cube = abs(np.linalg.norm(ee_pos - cube_upper))
            reward -= 30 * dist_to_cube

            # 检查是否满足接近完成条件
            if self._is_above_object(ee_pos, cube_upper):
                # 完成接近阶段，给予正向奖励，进入抓取阶段
                reward += 3.0
                self.period["approach"] = 1
                self.upper = ee_pos
                print(self.period)
                print(f"ee_pos:{ee_pos},claw_center{claw_center},cube_center{cube_center},cube_upper{cube_upper}")
            return reward
            # 进入抓取阶段前先张开手指
        elif self.period["grasp"] == 0:
            reward = -20.0 + 1 * max(self.num_steps - self.steps + 1, 0)

            return reward

        # 阶段2: remove (搬运)
        if self.period["remove"] == 0:
            # 搬运奖励：距离目标点越近奖励越高
            dist_to_dest = np.linalg.norm(cube_center - self.destination)
            reward += (50.0 - 50 * dist_to_dest)
            if abs(np.linalg.norm(ee_pos - cube_upper)) >= 0.5:
                self.period["approach"] = 0
                self.period["grasp"] = 0
            print(self.period)
            print(f"ee_pos:{ee_pos},claw_center{claw_center},cube_center{cube_center},cube_upper{cube_upper}")

            # 检查是否放置成功
            if dist_to_dest < self.place_threshold:
                reward += 100.0  # 任务完成奖励
                self.period["remove"] = 1
                self.open_claw()
                print(self.period)
                print(f"ee_pos:{ee_pos},claw_center{claw_center},cube_center{cube_center},cube_upper{cube_upper}")
            return reward

        # 所有阶段完成，不再给额外奖励（任务终止）
        return 0.0

    def observation(self):
        """构造当前观察"""
        ee_pos, ee_vel = self._get_ee_info()
        cube_center, cube_upper = self._get_cube_info()

        observation = np.array(cube_center) - np.array(ee_pos)


        destination = self.destination - np.array(cube_center)

        approach = self.period["approach"]
        remove = self.period["remove"]

        obs_dict = {
            "observation": observation.astype(np.float32),

            "approach": approach,

            "remove": remove,
            "destination": destination.astype(np.float32)
        }
        return obs_dict

    def is_terminated(self):
        if self.period["remove"] == 1:
            return True, False
        elif self.steps >= self.num_steps:
            return False, True
        else:
            return False, False

    def reset(self, seed=None):
        """重置环境"""
        super().reset(seed=seed)
        # 重置仿真
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        # p.setTimeStep(1.0 / 240.0)
        p.resetDebugVisualizerCamera(cameraDistance=1.5,
                                     cameraYaw=50,
                                     cameraPitch=-30,
                                     cameraTargetPosition=[0.3, 0, 0.2])
        # 重新加载模型
        self.plane_id = p.loadURDF("plane.urdf")
        self.panda_id = p.loadURDF("franka_panda/panda.urdf", [0, 0, 0], useFixedBase=True)
        # self.table_id = p.loadURDF("table/table.urdf", [0.5, 0, 0], globalScaling=0.9)
        x = random.uniform(0.10, 0.55)
        y = random.uniform(-0.4, 0.55)
        cube_pos = [0.25, 0.25, 0.1]
        self.cube_id = p.loadURDF("cube.urdf", cube_pos, globalScaling=0.05)
        p.changeDynamics(self.cube_id, -1, lateralFriction=0.9, mass=0.5, spinningFriction=0.6, rollingFriction=0.01)
        # 重新获取关节ID
        self.joint_indices = [0, 1, 2, 3, 4, 5, 6]
        self.leftfinger_id = 9
        self.rightfinger_id = 10

        # 设置初始关节位置
        for i, idx in enumerate(self.joint_indices):
            p.resetJointState(self.panda_id, idx, self.netrual_positions[i])
        p.resetJointState(self.panda_id, self.leftfinger_id, 0.04)
        p.resetJointState(self.panda_id, self.rightfinger_id, 0.04)

        # 重置阶段标志
        self.period = {"approach": 0, "grasp": 0, "remove": 0}

        # 多步仿真使物理稳定
        for _ in range(100):
            p.stepSimulation()
        self.steps = 0

        # 返回初始观察
        return self.observation(), {}

    def step(self, action):
        """执行一步动作"""
        # 应用动作
        self._apply_action(action)

        # 计算奖励
        reward = self._compute_reward()

        # 获取新的观察
        obs = self.observation()

        # 判断是否终止
        self.steps += 1
        # print(self.steps)
        terminated, truncated = self.is_terminated()

        # 额外信息（可选）
        info = {}

        return obs, reward, terminated, truncated, info

    def close(self):
        p.disconnect()

    def render(self, mode='human'):
        """
        由于 PyBullet GUI 会自动更新，这里只需返回 True 或 None
        """
        if self.render_mode:
            # 可选：添加相机视角设置或强制步进
            pass
        else:
            # 如果非渲染模式，也可以返回空
            pass
        # 返回 None 即可满足 SB3 接口要求
        return None
