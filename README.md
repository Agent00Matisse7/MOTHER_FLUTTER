<img width="1728" height="1117" alt="Screenshoot simulation" src="https://github.com/user-attachments/assets/ae9d8cd4-5b92-4e8e-8213-de67a61c5039" />
<h1>MOTHER🦋FLUTTER</h1>
<h2>Monarch Butterfly (<i>Danaus plexippus</i>) Detection, Physics &amp; Reinforcement Learning Flight Simulation Prototype, v0.4 as of 11/29/2026</h2>
<br>

<div>
  <h3>Idea and Planning</h3>
  <p>I have always loved butterflies from a young age. I wanted to know the names of the butterflies I saw growing up while playing in my grandmother's yard. I still have that same curiosity to learn more about <b>lepidopterology</b>.</p>
  <p>In late April of 2026, I expanded from on-device species recognition into full-stack computational modeling of the <b>Monarch butterfly (<i>Danaus plexippus</i>)</b>—combining YOLOv8/YOLO11 computer vision, empirical aerodynamic modeling, and a 3D MuJoCo reinforcement learning flight simulator.</p>

  <h3>Data Phase (Data Collection, Research &amp; Auto-Labeling)</h3>
  <p><i>*Note: Raw, sanitized image files are stored under the <code>Pre-Flutter later after uplouding via Git. File is over 4GB in storage</code> directory.</i></p>
  <p>To build a high-volume Monarch dataset without manually drawing tens of thousands of bounding boxes, I built a <b>Teacher-Student pseudo-labeling pipeline</b> on an Apple Silicon M4 Pro (24GB RAM) using PyTorch Metal Performance Shaders (<code>mps</code>):</p>
  <ul>
    <li><b>Step 1 — Train Teacher Model:</b> Trained an initial YOLOv8 Nano teacher model (<code>monarch_teacher/v12</code>) on a hand-verified Roboflow seed dataset.</li>
    <li><b>Step 2 — Memory-Safe Batch Auto-Labeling:</b> Streamed 85,000+ unannotated Kaggle butterfly images through the teacher model using <code>stream=True</code> to generate YOLO bounding-box <code>.txt</code> labels without overflowing system RAM, then consolidated all label directories via <code>master.py</code>.</li>
    <li><b>Step 3 — Master Dataset Training:</b> Dynamically generated a unified YAML configuration (<code>auto_monarch.yaml</code>) and trained the consolidated dataset at <code>640x640</code> resolution with a batch size of 32.</li>
  </ul>

  <h4>1. Teacher Model Training &amp; 85K Streamed Auto-Labeling</h4>
  <pre><code>import torch
from ultralytics import YOLO

def train_teacher_model():
    yaml_path = '/Users/devincoleman/Downloads/Monarch Butterfly.v1i.yolov8/data.yaml'
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = YOLO('yolov8n.pt')

    model.train(
        data=yaml_path,
        epochs=50,
        imgsz=640,
        batch=32,
        device=device,
        workers=8,
        project='monarch_teacher',
        name='v1'
    )

# Streamed auto-labeling across 85k+ images without RAM overflow
teacher = YOLO('/Users/devincoleman/PycharmProjects/Vivid_dream/monarch_teacher/v12/weights/best.pt')
results = teacher.predict(
    source='/Users/devincoleman/.cache/kagglehub/datasets/pnkjgpt/butterfly-classification-dataset/versions/4/The trainGame Butteflies/adonis',
    save_txt=True,
    save_conf=False,
    conf=0.5,
    device='mps',
    stream=True,
    project='auto_labels',
    name='adonis00',
    exist_ok=True
)

for i, r in enumerate(results):
    if i % 100 == 0:
        print(f"Processed {i}/85000 images...")</code></pre>

  <h4>2. Label Consolidation &amp; Master Dataset Training (<code>master.py</code>)</h4>
  <pre><code>import os
import shutil
import torch
import yaml
from ultralytics import YOLO

# Merge pseudo-label directories into master training set
source_folders = [
    '/Users/devincoleman/PycharmProjects/Vivid_dream/auto_labels/monarch_85k/labels',
    '/Users/devincoleman/PycharmProjects/Vivid_dream/auto_labels/monarch_85k2/labels',
    '/Users/devincoleman/PycharmProjects/Vivid_dream/auto_labels/predict/labels'
]
dest_folder = '/Users/devincoleman/Downloads/Monarch_Master_Dataset/train/labels'
os.makedirs(dest_folder, exist_ok=True)

for folder in source_folders:
    if not os.path.exists(folder):
        print(f"Warning: Folder not found: {folder}")
        continue
    for f in os.listdir(folder):
        if f.endswith('.txt'):
            shutil.copy(os.path.join(folder, f), os.path.join(dest_folder, f))

# Generate YAML and train master Monarch detector
yaml_path = '/Users/devincoleman/Downloads/auto_monarch.yaml'
data_config = {
    'path': '/Users/devincoleman/Downloads/Monarch_Master_Dataset/train',
    'train': 'images',
    'val': 'images',
    'names': {0: 'monarch'}
}
with open(yaml_path, 'w') as f:
    yaml.dump(data_config, f)

model = YOLO('yolov8n.pt')
model.train(
    data=yaml_path,
    epochs=50,
    imgsz=640,
    batch=32,
    device='mps',
    workers=8,
    exist_ok=True
)</code></pre>

  <h3>Real-Time Validation ("Flutter Doppelgänger" Live Inference)</h3>
  <p>Before deploying to iOS, the Monarch weights were benchmarked locally in real time using OpenCV and <code>mss</code> across two modes: live webcam feed and an <code>800x800</code> screen-capture region.</p>

  <pre><code>import cv2
import numpy as np
import mss
from ultralytics import YOLO

model = YOLO('/Users/devincoleman/PycharmProjects/Vivid_dream/monarch_teacher/v12/weights/best.pt')
selection = input("Please select method for testing. Enter '1' for camera, '2' for screen grab: ").strip()

if selection == '1':
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = model.predict(frame, conf=0.3, device='mps', verbose=False)
        cv2.imshow("Flutter Doppelgänger - Camera Mode", results[0].plot())
        if cv2.waitKey(1) &amp; 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

elif selection == '2':
    monitor = {"top": 0, "left": 0, "width": 800, "height": 800}
    with mss.mss() as sct:
        print("Monitoring screen. Press 'q' to stop.")
        while True:
            screen_img = np.array(sct.grab(monitor))
            frame = cv2.cvtColor(screen_img, cv2.COLOR_BGRA2BGR)
            results = model.predict(frame, conf=0.5, device='mps', verbose=False)
            cv2.imshow("Flutter Doppelgänger - Screen Region Mode", results[0].plot())
            if cv2.waitKey(1) &amp; 0xFF == ord('q'):
                break
    cv2.destroyAllWindows()</code></pre>

  <h3>Aerodynamic Modeling &amp; 3D MuJoCo Flight Simulation (<i>Danaus plexippus</i>)</h3>
  <p>To simulate realistic Monarch flight dynamics, I paired anatomical parameters of <i>Danaus plexippus</i> (total wing area $A = 0.003336\text{ m}^2$, male mass $0.56\text{ g}$, female mass $0.53\text{ g}$, standard air density $\rho = 1.225\text{ kg/m}^3$) with a custom 3D articulated mesh model (<code>butterfly.xml</code>) and a Gymnasium reinforcement learning environment trained via <b>Proximal Policy Optimization (PPO)</b>:</p>
  <ul>
    <li><b>Morphological Rig (<code>butterfly.xml</code>):</b> Multi-body MuJoCo rig featuring a free-joint thorax, eyes, face, legs, and articulated left/right forewings and hindwings driven by four position actuators (<code>act_left_flap</code>, <code>act_right_flap</code>, <code>act_left_twist</code>, <code>act_right_twist</code>).</li>
    <li><b>Quasi-Steady Aerodynamics (<code>lift.py</code> &amp; <code>Flight_DAnaus.py</code>):</b> Computes dynamic pressure $q = \frac{1}{2}\rho v^2$, angle of attack (AoA), downstroke Leading-Edge Vortex (LEV) lift enhancement ($C_L$), induced drag ($C_D$), body drag, and viscous rotational damping directly on the wing sub-bodies.</li>
    <li><b>PPO Flight Control (<code>simulatorDp.py</code> / <code>Flight_DAnaus.py</code>):</b> Combines a sinusoidal flapping/supination bias ($\sim 8\text{–}10\text{ Hz}$) with neural network policy residuals to stabilize altitude, orientation, and forward flight velocity.</li>
  </ul>

  <h4>1. Morphological Lift Feasibility Calculator (<code>lift.py</code>)</h4>
  <pre><code>import numpy as np

RHO = 1.225          # Air density (kg/m^3)
AREA = 0.003336      # Total wing area (m^2)
G = 9.80665          # Gravity (m/s^2)
MASS_MALE = 0.00056  # kg (0.56 g)
MASS_FEMALE = 0.00053  # kg (0.53 g)

def lift_force(cl: float, v: float, rho: float = RHO, area: float = AREA) -> float:
    if v &lt; 0 or cl &lt; 0:
        raise ValueError("Velocity and lift coefficient must be non-negative")
    return 0.5 * rho * (v ** 2) * area * cl

def check_flight_feasibility(cl: float, v: float, sex: str = "female") -> dict:
    mass = MASS_MALE if sex.lower() == "male" else MASS_FEMALE
    lift = lift_force(cl, v)
    weight = mass * G
    return {
        "lift_N": lift,
        "weight_N": weight,
        "feasible": lift &gt;= weight
    }</code></pre>

  <h4>2. MuJoCo Monarch Articulated Model (<code>butterfly.xml</code>)</h4>
  <pre><code>&lt;mujoco model="monarch_butterfly_v3"&gt;
    &lt;compiler autolimits="true" coordinate="local" inertiafromgeom="true" meshdir="." texturedir="."/&gt;
    &lt;option gravity="0 0 -9.81" timestep="0.002" iterations="50" solver="PGS"&gt;
        &lt;flag energy="enable" contact="enable"/&gt;
    &lt;/option&gt;

    &lt;default&gt;
        &lt;default class="wing"&gt;
            &lt;geom type="mesh" density="5" group="1" contype="0" conaffinity="0"/&gt;
            &lt;joint type="hinge" damping="0.05" armature="0.01"/&gt;
            &lt;position kp="15.0" ctrlrange="-1.2 1.2" forcerange="-1.0 1.0"/&gt;
        &lt;/default&gt;
        &lt;default class="body_part"&gt;
            &lt;geom density="500"/&gt;
        &lt;/default&gt;
    &lt;/default&gt;

    &lt;asset&gt;
        &lt;mesh name="body_mesh" file="BUTTBODY.obj" scale="0.01 0.01 0.01"/&gt;
        &lt;mesh name="eye_mesh" file="BUTTEYE.obj" scale="0.01 0.01 0.01"/&gt;
        &lt;mesh name="face_mesh" file="BUTTFACE.obj" scale="0.01 0.01 0.01"/&gt;
        &lt;mesh name="piez_mesh" file="BUTTPIEZ.obj" scale="0.01 0.01 0.01"/&gt;
        &lt;mesh name="left_forewing_mesh" file="BUTTWIFR.obj" scale="0.01 0.01 0.01"/&gt;
        &lt;mesh name="right_forewing_mesh" file="BUTTWIFR.obj" scale="0.01 -0.01 0.01"/&gt;
        &lt;mesh name="left_hindwing_mesh" file="BUTTWIBA.obj" scale="0.01 0.01 0.01"/&gt;
        &lt;mesh name="right_hindwing_mesh" file="BUTTWIBA.obj" scale="0.01 -0.01 0.01"/&gt;
    &lt;/asset&gt;

    &lt;worldbody&gt;
        &lt;light pos="0 0 10" dir="0 0 -1" diffuse="1 1 1"/&gt;
        &lt;body name="thorax" pos="0 0 1" childclass="body_part"&gt;
            &lt;freejoint name="root"/&gt;
            &lt;geom type="mesh" mesh="body_mesh" mass="0.0002"/&gt;
            &lt;body name="eyes" pos="0.01 0 0.005"&gt;&lt;geom type="mesh" mesh="eye_mesh"/&gt;&lt;/body&gt;
            &lt;body name="face" pos="0.015 0 0"&gt;&lt;geom type="mesh" mesh="face_mesh"/&gt;&lt;/body&gt;
            &lt;body name="legs" pos="0 0 -0.005"&gt;&lt;geom type="mesh" mesh="piez_mesh"/&gt;&lt;/body&gt;

            &lt;body name="left_wing_root" pos="0 0.005 0.01" childclass="wing"&gt;
                &lt;joint name="left_flap" axis="1 0 0" range="-70 70"/&gt;
                &lt;geom mesh="left_forewing_mesh" pos="0.01 0.02 0" euler="0 0 15"/&gt;
                &lt;body name="left_wing_sub" pos="0.01 0.03 0"&gt;
                    &lt;joint name="left_wing_twist" axis="0 1 0" range="-20 20"/&gt;
                    &lt;geom mesh="left_hindwing_mesh" pos="-0.02 -0.005 0"/&gt;
                &lt;/body&gt;
            &lt;/body&gt;

            &lt;body name="right_wing_root" pos="0 -0.005 0.01" childclass="wing"&gt;
                &lt;joint name="right_flap" axis="1 0 0" range="-70 70"/&gt;
                &lt;geom mesh="right_forewing_mesh" pos="0.01 -0.02 0" euler="0 0 -15"/&gt;
                &lt;body name="right_wing_sub" pos="0.01 -0.03 0"&gt;
                    &lt;joint name="right_wing_twist" axis="0 1 0" range="-20 20"/&gt;
                    &lt;geom mesh="right_hindwing_mesh" pos="-0.02 0.005 0"/&gt;
                &lt;/body&gt;
            &lt;/body&gt;
        &lt;/body&gt;
    &lt;/worldbody&gt;

    &lt;actuator&gt;
        &lt;position name="act_left_flap" joint="left_flap" class="wing"/&gt;
        &lt;position name="act_right_flap" joint="right_flap" class="wing"/&gt;
        &lt;position name="act_left_twist" joint="left_wing_twist" class="wing" kp="2.0"/&gt;
        &lt;position name="act_right_twist" joint="right_wing_twist" class="wing" kp="2.0"/&gt;
    &lt;/actuator&gt;
&lt;/mujoco&gt;</code></pre>

  <h4>3. Quasi-Steady Aerodynamics &amp; PPO Flight Environment (<code>Flight_DAnaus.py</code>)</h4>
  <pre><code>import time
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

def wing_aerodynamic_forces(
    model, data, wing_body_id, flap_angle, flap_velocity, twist_angle,
    air_density=1.225, wing_area=0.003336 / 2, base_cl=1.5, base_cd=0.3
):
    body_vel = data.qvel[:3]
    wing_vel_local = flap_velocity * np.array([0, 1, 0])
    rel_vel = body_vel + wing_vel_local
    v_mag = np.linalg.norm(rel_vel)
    if v_mag &lt; 0.01:
        return np.zeros(3), np.zeros(3)

    rel_vel_norm = rel_vel / v_mag
    wing_normal_local = np.array([np.sin(twist_angle), 0, np.cos(twist_angle)])
    rot_flap = np.array([
        [1, 0, 0],
        [0, np.cos(flap_angle), -np.sin(flap_angle)],
        [0, np.sin(flap_angle), np.cos(flap_angle)]
    ])
    wing_normal = rot_flap @ wing_normal_local
    aoa = np.pi / 2 - np.arccos(np.clip(np.dot(wing_normal, -rel_vel_norm), -1.0, 1.0))

    # Downstroke LEV lift boost and induced drag
    cl = base_cl * np.sin(2 * aoa) * (1.0 if flap_velocity &lt; 0 else 0.4)
    cd = base_cd + 1.2 * (np.sin(aoa) ** 2)

    q = 0.5 * air_density * (v_mag ** 2)
    lift_mag = q * wing_area * cl
    drag_mag = q * wing_area * cd

    lift_dir = np.cross(np.cross(rel_vel_norm, wing_normal), rel_vel_norm)
    lift_dir = lift_dir / np.linalg.norm(lift_dir) if np.linalg.norm(lift_dir) &gt; 1e-6 else wing_normal

    force_local = lift_mag * lift_dir + drag_mag * (-rel_vel_norm)
    force_world = rot_flap @ force_local
    return force_world, np.zeros(3)

class ButterflyRealisticEnv(gym.Env):
    def __init__(self, xml_path='butterfly.xml'):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.thorax_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'thorax')
        self.left_wing_sub_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'left_wing_sub')
        self.right_wing_sub_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'right_wing_sub')

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        obs_dim = self.model.nq + self.model.nv + 6
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.step_count = 0
        self.flap_phase = 0.0
        self.air_density = 1.225

    def get_obs(self):
        return np.concatenate([
            self.data.qpos.flatten(),
            self.data.qvel.flatten(),
            [self.flap_phase],
            [self.step_count / 1000.0],
            [np.linalg.norm(self.data.qvel[:3])],
            self.data.xfrc_applied[self.thorax_id][:3]
        ]).astype(np.float32)

    def step(self, action):
        self.step_count += 1
        self.flap_phase = (self.flap_phase + 0.15) % (2 * np.pi)

        flap_bias = 0.8 * np.sin(self.flap_phase)
        twist_bias = 0.2 * np.cos(self.flap_phase)

        self.data.ctrl[0] = np.clip(action[0] + flap_bias, -1, 1)
        self.data.ctrl[1] = np.clip(action[1] + flap_bias, -1, 1)
        self.data.ctrl[2] = np.clip(action[2] + twist_bias, -1, 1) * 0.5
        self.data.ctrl[3] = np.clip(action[3] + twist_bias, -1, 1) * 0.5

        left_flap_angle = self.data.qpos[self.model.jnt_qposadr[self.model.joint('left_flap').id]]
        right_flap_angle = self.data.qpos[self.model.jnt_qposadr[self.model.joint('right_flap').id]]
        left_twist_angle = self.data.qpos[self.model.jnt_qposadr[self.model.joint('left_wing_twist').id]]
        right_twist_angle = self.data.qpos[self.model.jnt_qposadr[self.model.joint('right_wing_twist').id]]

        left_flap_vel = self.data.qvel[self.model.jnt_dofadr[self.model.joint('left_flap').id]]
        right_flap_vel = self.data.qvel[self.model.jnt_dofadr[self.model.joint('right_flap').id]]

        self.data.xfrc_applied[:] = 0
        left_f, left_t = wing_aerodynamic_forces(
            self.model, self.data, self.left_wing_sub_id, left_flap_angle, left_flap_vel, left_twist_angle
        )
        right_f, right_t = wing_aerodynamic_forces(
            self.model, self.data, self.right_wing_sub_id, right_flap_angle, right_flap_vel, right_twist_angle
        )

        self.data.xfrc_applied[self.left_wing_sub_id][:3] += left_f
        self.data.xfrc_applied[self.left_wing_sub_id][3:] += left_t
        self.data.xfrc_applied[self.right_wing_sub_id][:3] += right_f
        self.data.xfrc_applied[self.right_wing_sub_id][3:] += right_t

        vel = self.data.qvel[:3]
        speed = np.linalg.norm(vel)
        if speed &gt; 0.01:
            drag_mag = 0.5 * self.air_density * (speed ** 2) * 1.0 * 0.001
            self.data.xfrc_applied[self.thorax_id][:3] += drag_mag * (-vel / speed)

        self.data.xfrc_applied[self.thorax_id][3:] -= 0.005 * self.data.qvel[3:6]
        mujoco.mj_step(self.model, self.data)

        pos = self.data.body('thorax').xpos
        height = pos[2]
        dist = np.linalg.norm(pos - np.array([0, 0, 1.5]))
        uprightness = self.data.body('thorax').xmat.reshape(3, 3)[2, 2]
        speed_reward = np.exp(-abs(speed - 2.5) / 1.0)

        smoothness = -0.05 * np.sum(np.abs(action - self.prev_action)) if hasattr(self, 'prev_action') else 0.0
        self.prev_action = action.copy()

        reward = (
            3.0 * np.exp(-dist / 1.0)
            + 1.5 * max(0, uprightness)
            + 1.0 * np.exp(-abs(height - 1.5) / 0.5)
            + 0.8 * speed_reward
            - 0.01 * np.sum(np.square(action))
            + smoothness
        )

        terminated = bool(height &lt; 0.1 or height &gt; 4.0 or uprightness &lt; 0.0 or dist &gt; 5.0)
        truncated = self.step_count &gt; 1000
        return self.get_obs(), reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = np.random.uniform(-0.5, 0.5, 3) + [0, 0, 1.2]
        self.data.qpos[3:7] = [1, 0, 0, 0]
        self.step_count = 0
        self.flap_phase = np.random.uniform(0, 2 * np.pi)
        if hasattr(self, 'prev_action'):
            delattr(self, 'prev_action')
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs(), {}</code></pre>

  <h3>Mobile Deployment &amp; Core ML Conversion</h3>
  <p>To run natively on iOS via Swift, the trained model was quantized and converted from a TensorFlow SavedModel into an Apple Core ML package (<code>.mlpackage</code>) using <code>coremltools</code> with an explicit <code>(1, 192, 192, 3)</code> input tensor specification:</p>

  <pre><code>import coremltools as ct
import tensorflow as tf

saved_model_dir = "/Users/devincoleman/PycharmProjects/Automaton_butterfly/best_saved_model_split"

model = ct.convert(
    saved_model_dir,
    convert_to="mlprogram",
    inputs=[ct.TensorType(name="images", shape=(1, 192, 192, 3))]
)

output_path = "/Users/devincoleman/PycharmProjects/Automaton_butterfly/MotherFlutter.mlpackage"
model.save(output_path)

print(f"Successfully converted to Core ML! Saved to: {output_path}")</code></pre>
</div>

