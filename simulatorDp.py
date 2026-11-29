import mujoco
import mujoco.viewer
import numpy as np
import time
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO


# Aerodynamic forces function remains unchanged from your original logic
def wing_aerodynamic_forces(model, data, wing_body_id, flap_angle, flap_velocity, twist_angle, air_density=1.225,
                            wing_area=0.003336 / 2, base_cl=1.5, base_cd=0.3):
    body_vel = data.qvel[:3]
    wing_vel_local = flap_velocity * np.array([0, 1, 0])
    rel_vel = body_vel + wing_vel_local
    v_mag = np.linalg.norm(rel_vel)
    if v_mag < 0.01: return np.zeros(3), np.zeros(3)

    rel_vel_norm = rel_vel / v_mag
    wing_normal_local = np.array([np.sin(twist_angle), 0, np.cos(twist_angle)])
    rot_flap = np.array(
        [[1, 0, 0], [0, np.cos(flap_angle), -np.sin(flap_angle)], [0, np.sin(flap_angle), np.cos(flap_angle)]])
    wing_normal = rot_flap @ wing_normal_local
    aoa = np.pi / 2 - np.arccos(np.clip(np.dot(wing_normal, -rel_vel_norm), -1, 1))

    cl = base_cl * np.sin(2 * aoa) * (1 if flap_velocity < 0 else 0.4)
    cd = base_cd + 1.2 * np.sin(aoa) ** 2
    q = 0.5 * air_density * v_mag ** 2
    lift_mag, drag_mag = q * wing_area * cl, q * wing_area * cd

    lift_dir = np.cross(np.cross(rel_vel_norm, wing_normal), rel_vel_norm)
    if np.linalg.norm(lift_dir) > 1e-6:
        lift_dir /= np.linalg.norm(lift_dir)
    else:
        lift_dir = wing_normal

    force_world = rot_flap @ (lift_mag * lift_dir - drag_mag * rel_vel_norm)
    return force_world, np.zeros(3)


class ButterflyRealisticEnv(gym.Env):
    def __init__(self, xml_path):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.thorax_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'thorax')
        self.left_wing_sub_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'left_wing_sub')
        self.right_wing_sub_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'right_wing_sub')
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(27,), dtype=np.float32)
        self.step_count = 0
        self.flap_phase = 0.0

    def get_obs(self):
        return np.concatenate([
            self.data.qpos.flatten(), self.data.qvel.flatten(),
            [self.flap_phase], [self.step_count / 1000.0],
            [np.linalg.norm(self.data.qvel[:3])], self.data.xfrc_applied[self.thorax_id][:3]
        ]).astype(np.float32)

    def step(self, action):
        self.step_count += 1
        self.flap_phase = (self.flap_phase + 0.15) % (2 * np.pi)

        self.data.ctrl[0] = np.clip(action[0] + 0.8 * np.sin(self.flap_phase), -1, 1)
        self.data.ctrl[1] = np.clip(action[1] + 0.8 * np.sin(self.flap_phase), -1, 1)
        self.data.ctrl[2] = np.clip(action[2] + 0.2 * np.cos(self.flap_phase), -1, 1) * 0.5
        self.data.ctrl[3] = np.clip(action[3] + 0.2 * np.cos(self.flap_phase), -1, 1) * 0.5

        self.data.xfrc_applied[:] = 0
        for side_id, side_idx in [(self.left_wing_sub_id, 0), (self.right_wing_sub_id, 1)]:
            f, t = wing_aerodynamic_forces(self.model, self.data, side_id, self.data.qpos[7 + side_idx],
                                           self.data.qvel[6 + side_idx], self.data.qpos[9 + side_idx])
            self.data.xfrc_applied[side_id][:3] += f

        mujoco.mj_step(self.model, self.data)

        pos = self.data.body('thorax').xpos
        height = pos[2]
        uprightness = self.data.body('thorax').xmat.reshape(3, 3)[2, 2]

        # ADDED: Forward velocity reward (x-axis)
        forward_vel = self.data.qvel[0]

        reward = (
                2.0 * np.exp(-abs(height - 4.0) / 0.5) +  # Keep height 4.0
                1.5 * max(0, uprightness) +  # Stay upright
                1.0 * np.clip(forward_vel, 0, 2.0) +  # ADDED: Forward flight reward
                -0.01 * np.sum(np.square(action))  # Efficiency
        )

        # Relaxed termination to prevent frequent resets
        terminated = bool(height < 1.0 or height > 10.0 or uprightness < -0.5)

        # CHANGED: Increased step count from 1000 to 10000 for longer flight
        truncated = self.step_count > 10000
        return self.get_obs(), reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [0, 0, 4.0]
        self.data.qpos[3:7] = [1, 0, 0, 0]
        self.step_count = 0
        self.flap_phase = np.random.uniform(0, 2 * np.pi)
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs(), {}


if __name__ == "__main__":
    env = ButterflyRealisticEnv('butterfly.xml')
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=1e-4)
    print("🦋 Training for stable forward flight at height 4.0...")
    model.learn(total_timesteps=300000)

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        obs, _ = env.reset()
        while viewer.is_running():
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            # Viewer reset logic
            if terminated or truncated:
                obs, _ = env.reset()
            viewer.sync()
            time.sleep(0.002)