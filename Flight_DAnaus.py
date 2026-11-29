import mujoco
import mujoco.viewer
import numpy as np
import time
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO


def wing_aerodynamic_forces(
        model, data, wing_body_id, flap_angle, flap_velocity, twist_angle, air_density=1.225,
        wing_area=0.003336 / 2,  # Per wing, based on provided total area ~0.003336 m²
        base_cl=1.5, base_cd=0.3
):
    """
    Improved quasi-steady aerodynamic model for butterfly wings.
    Based on real insect flight aerodynamics:
    - Leading-edge vortex enhances lift during downstroke.
    - Clap-and-fling mechanism at stroke reversal (not fully modeled here).
    - Force decomposition into lift (normal to wing) and drag (parallel).
    - Angle of attack (AoA) from flap and twist.

    Returns force vector in world coordinates and torque.
    """
    # Effective velocity: combination of flapping and body velocity
    body_vel = data.qvel[:3]  # Thorax linear velocity
    wing_vel_local = flap_velocity * np.array([0, 1, 0])  # Approximate wing tip velocity in local frame
    rel_vel = body_vel + wing_vel_local  # Simplified; in reality, integrate over wing
    v_mag = np.linalg.norm(rel_vel)
    if v_mag < 0.01:
        return np.zeros(3), np.zeros(3)  # No flow, no forces

    # Normalized relative velocity
    rel_vel_norm = rel_vel / v_mag

    # Wing orientation: assume wing normal is along z in local, adjusted by flap and twist
    # Simplified wing normal (upward during downstroke)
    wing_normal_local = np.array([np.sin(twist_angle), 0, np.cos(twist_angle)])  # Twist affects pitch
    # Rotate by flap (around x-axis)
    rot_flap = np.array([
        [1, 0, 0],
        [0, np.cos(flap_angle), -np.sin(flap_angle)],
        [0, np.sin(flap_angle), np.cos(flap_angle)]
    ])
    wing_normal = rot_flap @ wing_normal_local

    # Angle of attack (AoA): angle between wing plane and relative velocity
    aoa = np.pi / 2 - np.arccos(np.dot(wing_normal, -rel_vel_norm))  # High AoA in flapping

    # Lift and drag coefficients (empirical for insects)
    # CL peaks at high AoA due to LEV; CD increases with AoA
    cl = base_cl * np.sin(2 * aoa) * (1 if flap_velocity < 0 else 0.4)  # Higher in downstroke
    cd = base_cd + 1.2 * np.sin(aoa) ** 2

    # Dynamic pressure
    q = 0.5 * air_density * v_mag ** 2

    # Forces in local wing frame
    lift_mag = q * wing_area * cl
    drag_mag = q * wing_area * cd

    # Directions: lift perpendicular to vel, drag parallel
    lift_dir = np.cross(np.cross(rel_vel_norm, wing_normal), rel_vel_norm)
    if np.linalg.norm(lift_dir) > 1e-6:
        lift_dir /= np.linalg.norm(lift_dir)
    else:
        lift_dir = wing_normal

    drag_dir = -rel_vel_norm

    force_local = lift_mag * lift_dir + drag_mag * drag_dir

    # Transform to world coordinates (simplified; use xmat for accuracy)
    # Here we approximate; for precision, use site or geom orientation
    force_world = rot_flap @ force_local  # Need full body rotation

    # Torque: apply at wing root, but simplified to zero for now (or compute lever arm)
    torque = np.zeros(3)  # Can add based on force application point

    return force_world, torque


class ButterflyRealisticEnv(gym.Env):
    def __init__(self, xml_path):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # Body IDs for force application
        self.thorax_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'thorax')
        self.left_wing_root_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'left_wing_root')
        self.right_wing_root_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'right_wing_root')
        self.left_wing_sub_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'left_wing_sub')
        self.right_wing_sub_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'right_wing_sub')

        # 4 actuators: left/right flap and twist
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        # Expanded observation space
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(30,),
                                            dtype=np.float32)  # More states for better learning

        self.step_count = 0
        self.flap_phase = 0.0
        self.air_density = 1.225  # Standard air density kg/m³
        self.mass = 0.00053  # Average mass ~0.53g
        self.wing_area_per_side = 0.003336 / 2  # From provided script

    def get_obs(self):
        """Enhanced observations"""
        return np.concatenate([
            self.data.qpos.flatten(),  # All positions
            self.data.qvel.flatten(),  # All velocities
            [self.flap_phase],
            [self.step_count / 1000.0],
            [np.linalg.norm(self.data.qvel[:3])],  # Speed
            self.data.xfrc_applied[self.thorax_id][:3]  # Current forces (feedback)
        ]).astype(np.float32)

    def step(self, action):
        self.step_count += 1
        self.flap_phase = (self.flap_phase + 0.15) % (2 * np.pi)  # Wing beat frequency ~8-10 Hz equivalent

        # Sinusoidal bias for natural flapping (butterflies flap ~5-12 Hz)
        flap_bias = 0.8 * np.sin(self.flap_phase)  # Increased amplitude for full stroke
        twist_bias = 0.2 * np.cos(self.flap_phase)  # Supination/pronation

        # Apply controls with bias
        self.data.ctrl[0] = np.clip(action[0] + flap_bias, -1, 1)  # Left flap
        self.data.ctrl[1] = np.clip(action[1] + flap_bias, -1, 1)  # Right flap
        self.data.ctrl[2] = np.clip(action[2] + twist_bias, -1, 1) * 0.5  # Left twist (amplified range)
        self.data.ctrl[3] = np.clip(action[3] + twist_bias, -1, 1) * 0.5  # Right twist

        # Get current states
        left_flap_angle = self.data.qpos[self.model.jnt_qposadr[self.model.joint('left_flap').id]]
        right_flap_angle = self.data.qpos[self.model.jnt_qposadr[self.model.joint('right_flap').id]]
        left_twist_angle = self.data.qpos[self.model.jnt_qposadr[self.model.joint('left_wing_twist').id]]
        right_twist_angle = self.data.qpos[self.model.jnt_qposadr[self.model.joint('right_wing_twist').id]]

        left_flap_vel = self.data.qvel[self.model.jnt_dofadr[self.model.joint('left_flap').id]]
        right_flap_vel = self.data.qvel[self.model.jnt_dofadr[self.model.joint('right_flap').id]]

        # Reset external forces
        self.data.xfrc_applied[:] = 0

        # Compute and apply aero forces to wings (propagates through joints)
        left_force, left_torque = wing_aerodynamic_forces(
            self.model, self.data, self.left_wing_sub_id, left_flap_angle, left_flap_vel, left_twist_angle
        )
        right_force, right_torque = wing_aerodynamic_forces(
            self.model, self.data, self.right_wing_sub_id, right_flap_angle, right_flap_vel, right_twist_angle
        )

        self.data.xfrc_applied[self.left_wing_sub_id][:3] += left_force
        self.data.xfrc_applied[self.left_wing_sub_id][3:] += left_torque
        self.data.xfrc_applied[self.right_wing_sub_id][:3] += right_force
        self.data.xfrc_applied[self.right_wing_sub_id][3:] += right_torque

        # Body drag (whole butterfly)
        vel = self.data.qvel[:3]
        speed = np.linalg.norm(vel)
        if speed > 0.01:
            drag_coeff = 1.0  # High for insects
            drag_area = 0.001  # Frontal area approx
            drag_mag = 0.5 * self.air_density * speed ** 2 * drag_coeff * drag_area
            drag_dir = -vel / speed
            self.data.xfrc_applied[self.thorax_id][:3] += drag_mag * drag_dir

        # Rotational damping (viscous air resistance)
        angular_vel = self.data.qvel[3:6]
        damping_coeff = 0.005  # Tuned for stability
        self.data.xfrc_applied[self.thorax_id][3:] -= damping_coeff * angular_vel

        # Gravity is already in model, but ensure mass is correct
        # Note: Update model masses if needed; current thorax mass=0.0002, but total ~0.0005

        mujoco.mj_step(self.model, self.data)

        # Reward design for realistic flight
        pos = self.data.body('thorax').xpos
        height = pos[2]
        target = np.array([0, 0, 1.5])  # Sun
        dist = np.linalg.norm(pos - target)

        # Orientation: use xmat to get up vector
        xmat = self.data.body('thorax').xmat.reshape(3, 3)
        up_vector = xmat[:, 2]  # World z-axis of body
        uprightness = up_vector[2]

        # Speed: butterflies fly ~2-5 m/s
        speed = np.linalg.norm(self.data.qvel[:3])
        speed_reward = np.exp(-abs(speed - 2.5) / 1.0)  # Prefer moderate speed

        # Flapping efficiency: penalize high control effort
        ctrl_effort = -0.01 * np.sum(np.square(action))

        # Smoothness: change in controls
        if hasattr(self, 'prev_action'):
            smoothness = -0.05 * np.sum(np.abs(action - self.prev_action))
        else:
            smoothness = 0
        self.prev_action = action.copy()

        reward = (
                3.0 * np.exp(-dist / 1.0) +  # Closer to target
                1.5 * max(0, uprightness) +
                1.0 * np.exp(-abs(height - 1.5) / 0.5) +
                0.8 * speed_reward +
                ctrl_effort +
                smoothness
        )

        # Termination
        terminated = bool(
            height < 0.1 or height > 4.0 or
            uprightness < 0.0 or
            dist > 5.0 or
            np.any(np.abs(pos[:2]) > 4.0)
        )

        truncated = self.step_count > 1000  # Episode limit

        return self.get_obs(), reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        mujoco.mj_resetData(self.model, self.data)

        # Random init near sun
        self.data.qpos[0:3] = np.random.uniform(-0.5, 0.5, 3) + [0, 0, 1.2]
        self.data.qpos[3:7] = [1, 0, 0, 0]  # Upright quaternion

        # Random joint positions
        joint_indices = [self.model.jnt_qposadr[i] for i in range(self.model.njnt) if i >= 7]
        self.data.qpos[joint_indices] = np.random.uniform(-0.3, 0.3, len(joint_indices))

        self.step_count = 0
        self.flap_phase = np.random.uniform(0, 2 * np.pi)
        delattr(self, 'prev_action') if hasattr(self, 'prev_action') else None

        mujoco.mj_forward(self.model, self.data)  # Update derived quantities
        return self.get_obs(), {}


if __name__ == "__main__":
    env = ButterflyRealisticEnv('butterfly.xml')

    # Improved PPO hyperparameters for complex dynamics
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=1e-4,  # Lower for stability
        n_steps=4096,  # Larger rollout
        batch_size=128,
        n_epochs=15,
        gamma=0.995,
        gae_lambda=0.96,
        clip_range=0.15,
        ent_coef=0.02,
        vf_coef=0.6
    )

    print("🦋 Training enhanced butterfly model...")
    print("Improvements:")
    print("- Quasi-steady aero with AoA, CL/CD variation")
    print("- Forces on wings, not thorax")
    print("- Better rewards for speed/uprightness")
    print("- Realistic params (density, area, mass)")

    model.learn(total_timesteps=500000)  # More steps for better learning

    print("\n✓ Training complete! Visualizing...")

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        obs, _ = env.reset()
        episode_reward = 0

        while viewer.is_running():
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward

            if terminated or truncated:
                print(f"Episode reward: {episode_reward:.2f}")
                obs, _ = env.reset()
                episode_reward = 0

            viewer.sync()
            time.sleep(0.002)