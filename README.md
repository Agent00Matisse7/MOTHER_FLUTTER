Click **Copy** on the code block below and paste it directly into your `README.md` on GitHub:

```markdown
![MuJoCo Monarch Butterfly Simulation](https://github.com/user-attachments/assets/ae9d8cd4-5b92-4e8e-8213-de67a61c5039)
*Work-in-progress (`v0.4`): Articulated Danaus plexippus multi-body rig loaded in MuJoCo (untextured mesh, 4-DOF wing actuators).*

# MOTHER🦋FLUTTER
### Monarch Butterfly (*Danaus plexippus*) Detection, Physics & Reinforcement Learning Flight Simulation
**Status:** Prototype `v0.4` (as of 11/29/2026)

---

## Idea and Planning
I have always loved butterflies from a young age. I wanted to know the names of the butterflies I saw growing up while playing in my grandmother's yard, and I still have that same curiosity to learn more about **lepidopterology**.

In late April 2026, I expanded from on-device species recognition into full-stack computational modeling of the **Monarch butterfly (*Danaus plexippus*)**—combining YOLOv8/YOLO11 computer vision, empirical aerodynamic modeling, and a 3D MuJoCo reinforcement learning flight simulator.

---

## Quickstart
```bash
git clone [https://github.com/Agent00Matisse7/MOTHER_FLUTTER.git](https://github.com/Agent00Matisse7/MOTHER_FLUTTER.git)
cd MOTHER_FLUTTER
pip install ultralytics opencv-python mss gymnasium mujoco stable-baselines3 coremltools pyyaml
```

---

## Data Phase (Data Collection, Research & Auto-Labeling)
> *Note: Raw, sanitized image files are organized under `Pre-Flutter/` (dataset >4 GB; hosted externally—link coming soon).*

To build a high-volume Monarch dataset without manually drawing tens of thousands of bounding boxes, I built a **Teacher-Student pseudo-labeling pipeline** on an Apple Silicon M4 Pro (24GB RAM) using PyTorch Metal Performance Shaders (`mps`):

* **Step 1 — Train Teacher Model:** Trained an initial YOLOv8 Nano teacher model (`monarch_teacher/v12`) on a hand-verified Roboflow seed dataset.
* **Step 2 — Memory-Safe Batch Auto-Labeling:** Streamed 85,000+ unannotated Kaggle butterfly images through the teacher model using `stream=True` to generate YOLO bounding-box `.txt` labels without overflowing system RAM, then consolidated all label directories via `master.py`.
* **Step 3 — Master Dataset Training:** Dynamically generated a unified YAML configuration (`auto_monarch.yaml`) with a separate hand-verified validation split and trained the consolidated dataset at `640x640` resolution with a batch size of 32.

### 1. Teacher Model Training & 85K Streamed Auto-Labeling
```python
import torch
from ultralytics import YOLO

def train_teacher_model():
    yaml_path = "data/seed_monarch/data.yaml"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO("yolov8n.pt")

    model.train(
        data=yaml_path,
        epochs=50,
        imgsz=640,
        batch=32,
        device=device,
        workers=8,
        project="monarch_teacher",
        name="v1"
    )

# Streamed auto-labeling across 85k+ images without RAM overflow
teacher = YOLO("monarch_teacher/v12/weights/best.pt")
results = teacher.predict(
    source="data/unlabeled_butterflies/adonis",
    save_txt=True,
    save_conf=False,
    conf=0.5,
    device="mps",
    stream=True,
    project="auto_labels",
    name="adonis00",
    exist_ok=True
)

for i, r in enumerate(results):
    if i % 100 == 0:
        print(f"Processed {i}/85000 images...")
```

### 2. Label Consolidation & Master Dataset Training (`master.py`)
```python
import os
import shutil
import yaml
from ultralytics import YOLO

# Merge pseudo-label directories into master training set
source_folders = [
    "auto_labels/monarch_85k/labels",
    "auto_labels/monarch_85k2/labels",
    "auto_labels/predict/labels"
]
dest_folder = "data/Monarch_Master_Dataset/train/labels"
os.makedirs(dest_folder, exist_ok=True)

for folder in source_folders:
    if not os.path.exists(folder):
        print(f"Warning: Folder not found: {folder}")
        continue
    for f in os.listdir(folder):
        if f.endswith(".txt"):
            shutil.copy(os.path.join(folder, f), os.path.join(dest_folder, f))

# Generate YAML with a separate hand-verified validation split
yaml_path = "data/auto_monarch.yaml"
data_config = {
    "path": "data/Monarch_Master_Dataset",
    "train": "train/images",
    "val": "val/images",
    "names": {0: "monarch"}
}
with open(yaml_path, "w") as f:
    yaml.dump(data_config, f)

model = YOLO("yolov8n.pt")
model.train(
    data=yaml_path,
    epochs=50,
    imgsz=640,
    batch=32,
    device="mps",
    workers=8,
    exist_ok=True
)
```

---

## Real-Time Validation ("Flutter Doppelgänger" Live Inference)
Before deploying to iOS, the Monarch weights were benchmarked locally in real time using OpenCV and `mss` across two modes: live webcam feed and an `800x800` screen-capture region.

```python
import cv2
import numpy as np
import mss
from ultralytics import YOLO

model = YOLO("monarch_teacher/v12/weights/best.pt")
selection = input("Please select method for testing. Enter '1' for camera, '2' for screen grab: ").strip()

if selection == "1":
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = model.predict(frame, conf=0.3, device="mps", verbose=False)
        cv2.imshow("Flutter Doppelgänger - Camera Mode", results[0].plot())
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

elif selection == "2":
    monitor = {"top": 0, "left": 0, "width": 800, "height": 800}
    with mss.mss() as sct:
        print("Monitoring screen. Press 'q' to stop.")
        while True:
            screen_img = np.array(sct.grab(monitor))
            frame = cv2.cvtColor(screen_img, cv2.COLOR_BGRA2BGR)
            results = model.predict(frame, conf=0.5, device="mps", verbose=False)
            cv2.imshow("Flutter Doppelgänger - Screen Region Mode", results[0].plot())
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()
```

---

## Aerodynamic Modeling & 3D MuJoCo Flight Simulation (*Danaus plexippus*)
To simulate realistic Monarch flight dynamics, I paired anatomical parameters of *Danaus plexippus* (total wing area $A = 0.003336\text{ m}^2$, male mass $0.56\text{ g}$, female mass $0.53\text{ g}$, standard air density $\rho = 1.225\text{ kg/m}^3$) with a custom 3D articulated mesh model (`butterfly.xml`) and a Gymnasium reinforcement learning environment trained via **Proximal Policy Optimization (PPO)**:

* **Morphological Rig (`butterfly.xml`):** Multi-body MuJoCo rig featuring a free-joint thorax, eyes, face, legs, and articulated left/right forewings and hindwings driven by four position actuators (`act_left_flap`, `act_right_flap`, `act_left_twist`, `act_right_twist`).
* **Quasi-Steady Aerodynamics (`lift.py` & `Flight_DAnaus.py`):** Computes dynamic pressure $q = \frac{1}{2}\rho v^2$, angle of attack (AoA), downstroke Leading-Edge Vortex (LEV) lift enhancement ($C_L$), induced drag ($C_D$), body drag, and viscous rotational damping directly on the wing sub-bodies.
* **PPO Flight Control (`simulatorDp.py` / `Flight_DAnaus.py`):** Combines a sinusoidal flapping/supination bias ($\sim 8\text{–}10\text{ Hz}$) with neural network policy residuals to stabilize altitude, orientation, and forward flight velocity.

### Current RL Benchmarks (WIP — `v0.4`)
| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Algorithm** | PPO (Stable-Baselines3) | CPU (`mjpython simulatorDp.py`) |
| **Throughput** | ~3,308 FPS | 301,056 timesteps in 90s (147 iterations) |
| **Mean Episode Length** | 392 steps | Constant across run (see known issue below) |
| **Mean Episode Reward** | 863 | Constant across run |
| **Value Loss** | 1,170 → 0.0397 | Critic converged (`explained_variance = 1.0`) |

> **Known WIP Issue:** The policy currently plateaus at 392 steps / 863 reward because episodes terminate at the same boundary before the policy overcomes gravity/fixed bias. Next milestone: tuning actuator `forcerange`, aerodynamic lift scaling, and reward shaping.

### 1. Morphological Lift Feasibility Calculator (`lift.py`)
```python
import numpy as np

RHO = 1.225            # Air density (kg/m^3)
AREA = 0.003336        # Total wing area (m^2)
G = 9.80665            # Gravity (m/s^2)
MASS_MALE = 0.00056    # kg (0.56 g)
MASS_FEMALE = 0.00053  # kg (0.53 g)

def lift_force(cl: float, v: float, rho: float = RHO, area: float = AREA) -> float:
    if v < 0 or cl < 0:
        raise ValueError("Velocity and lift coefficient must be non-negative")
    return 0.5 * rho * (v ** 2) * area * cl

def check_flight_feasibility(cl: float, v: float, sex: str = "female") -> dict:
    mass = MASS_MALE if sex.lower() == "male" else MASS_FEMALE
    lift = lift_force(cl, v)
    weight = mass * G
    return {
        "lift_N": lift,
        "weight_N": weight,
        "feasible": lift >= weight
    }
```

### 2. MuJoCo Monarch Articulated Model (`butterfly.xml`)
```xml
<mujoco model="monarch_butterfly_v3">
    <compiler autolimits="true" coordinate="local" inertiafromgeom="true" meshdir="." texturedir="."/>
    <option gravity="0 0 -9.81" timestep="0.002" iterations="50" solver="PGS">
        <flag energy="enable" contact="enable"/>
    </option>

    <default>
        <default class="wing">
            <geom type="mesh" density="5" group="1" contype="0" conaffinity="0"/>
            <joint type="hinge" damping="0.05" armature="0.01"/>
            <position kp="15.0" ctrlrange="-1.2 1.2" forcerange="-1.0 1.0"/>
        </default>
        <default class="body_part">
            <geom density="500"/>
        </default>
    </default>

    <asset>
        <mesh name="body_mesh" file="BUTTBODY.obj" scale="0.01 0.01 0.01"/>
        <mesh name="eye_mesh" file="BUTTEYE.obj" scale="0.01 0.01 0.01"/>
        <mesh name="face_mesh" file="BUTTFACE.obj" scale="0.01 0.01 0.01"/>
        <mesh name="piez_mesh" file="BUTTPIEZ.obj" scale="0.01 0.01 0.01"/>
        <mesh name="left_forewing_mesh" file="BUTTWIFR.obj" scale="0.01 0.01 0.01"/>
        <mesh name="right_forewing_mesh" file="BUTTWIFR.obj" scale="0.01 -0.01 0.01"/>
        <mesh name="left_hindwing_mesh" file="BUTTWIBA.obj" scale="0.01 0.01 0.01"/>
        <mesh name="right_hindwing_mesh" file="BUTTWIBA.obj" scale="0.01 -0.01 0.01"/>
    </asset>

    <worldbody>
        <light pos="0 0 10" dir="0 0 -1" diffuse="1 1 1"/>
        <body name="thorax" pos="0 0 1" childclass="body_part">
            <freejoint name="root"/>
            <geom type="mesh" mesh="body_mesh" mass="0.0002"/>
            <body name="eyes" pos="0.01 0 0.005"><geom type="mesh" mesh="eye_mesh"/></body>
            <body name="face" pos="0.015 0 0"><geom type="mesh" mesh="face_mesh"/></body>
            <body name="legs" pos="0 0 -0.005"><geom type="mesh" mesh="piez_mesh"/></body>

            <body name="left_wing_root" pos="0 0.005 0.01" childclass="wing">
                <joint name="left_flap" axis="1 0 0" range="-70 70"/>
                <geom mesh="left_forewing_mesh" pos="0.01 0.02 0" euler="0 0 15"/>
                <body name="left_wing_sub" pos="0.01 0.03 0">
                    <joint name="left_wing_twist" axis="0 1 0" range="-20 20"/>
                    <geom mesh="left_hindwing_mesh" pos="-0.02 -0.005 0"/>
                </body>
            </body>

            <body name="right_wing_root" pos="0 -0.005 0.01" childclass="wing">
                <joint name="right_flap" axis="1 0 0" range="-70 70"/>
                <geom mesh="right_forewing_mesh" pos="0.01 -0.02 0" euler="0 0 -15"/>
                <body name="right_wing_sub" pos="0.01 -0.03 0">
                    <joint name="right_wing_twist" axis="0 1 0" range="-20 20"/>
                    <geom mesh="right_hindwing_mesh" pos="-0.02 0.005 0"/>
                </body>
            </body>
        </body>
    </worldbody>

    <actuator>
        <position name="act_left_flap" joint="left_flap" class="wing"/>
        <position name="act_right_flap" joint="right_flap" class="wing"/>
        <position name="act_left_twist" joint="left_wing_twist" class="wing" kp="2.0"/>
        <position name="act_right_twist" joint="right_wing_twist" class="wing" kp="2.0"/>
    </actuator>
</mujoco>
```

### 3. Quasi-Steady Aerodynamics & PPO Flight Environment (`Flight_DAnaus.py`)
```python
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

def wing_aerodynamic_forces(
    model, data, wing_body_id, flap_angle, flap_velocity, twist_angle,
    air_density=1.225, wing_area=0.003336 / 2, base_cl=1.5, base_cd=0.3
):
    body_vel = data.qvel[:3]
    wing_vel_local = flap_velocity * np.array([0, 1, 0])
    rel_vel = body_vel + wing_vel_local
    v_mag = np.linalg.norm(rel_vel)
    if v_mag < 0.01:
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
    cl = base_cl * np.sin(2 * aoa) * (1.0 if flap_velocity < 0 else 0.4)
    cd = base_cd + 1.2 * (np.sin(aoa) ** 2)

    q = 0.5 * air_density * (v_mag ** 2)
    lift_mag = q * wing_area * cl
    drag_mag = q * wing_area * cd

    lift_dir = np.cross(np.cross(rel_vel_norm, wing_normal), rel_vel_norm)
    lift_dir = lift_dir / np.linalg.norm(lift_dir) if np.linalg.norm(lift_dir) > 1e-6 else wing_normal

    force_local = lift_mag * lift_dir + drag_mag * (-rel_vel_norm)
    force_world = rot_flap @ force_local
    return force_world, np.zeros(3)

class ButterflyRealisticEnv(gym.Env):
    def __init__(self, xml_path="butterfly.xml"):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.thorax_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        self.left_wing_sub_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_wing_sub")
        self.right_wing_sub_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_wing_sub")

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

        left_flap_angle = self.data.qpos[self.model.jnt_qposadr[self.model.joint("left_flap").id]]
        right_flap_angle = self.data.qpos[self.model.jnt_qposadr[self.model.joint("right_flap").id]]
        left_twist_angle = self.data.qpos[self.model.jnt_qposadr[self.model.joint("left_wing_twist").id]]
        right_twist_angle = self.data.qpos[self.model.jnt_qposadr[self.model.joint("right_wing_twist").id]]

        left_flap_vel = self.data.qvel[self.model.jnt_dofadr[self.model.joint("left_flap").id]]
        right_flap_vel = self.data.qvel[self.model.jnt_dofadr[self.model.joint("right_flap").id]]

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
        if speed > 0.01:
            drag_mag = 0.5 * self.air_density * (speed ** 2) * 1.0 * 0.001
            self.data.xfrc_applied[self.thorax_id][:3] += drag_mag * (-vel / speed)

        self.data.xfrc_applied[self.thorax_id][3:] -= 0.005 * self.data.qvel[3:6]
        mujoco.mj_step(self.model, self.data)

        pos = self.data.body("thorax").xpos
        height = pos[2]
        dist = np.linalg.norm(pos - np.array([0, 0, 1.5]))
        uprightness = self.data.body("thorax").xmat.reshape(3, 3)[2, 2]
        speed_reward = np.exp(-abs(speed - 2.5) / 1.0)

        smoothness = -0.05 * np.sum(np.abs(action - self.prev_action)) if hasattr(self, "prev_action") else 0.0
        self.prev_action = action.copy()

        reward = (
            3.0 * np.exp(-dist / 1.0)
            + 1.5 * max(0, uprightness)
            + 1.0 * np.exp(-abs(height - 1.5) / 0.5)
            + 0.8 * speed_reward
            - 0.01 * np.sum(np.square(action))
            + smoothness
        )

        terminated = bool(height < 0.1 or height > 4.0 or uprightness < 0.0 or dist > 5.0)
        truncated = self.step_count > 1000
        return self.get_obs(), reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = np.random.uniform(-0.5, 0.5, 3) + [0, 0, 1.2]
        self.data.qpos[3:7] = [1, 0, 0, 0]
        self.step_count = 0
        self.flap_phase = np.random.uniform(0, 2 * np.pi)
        if hasattr(self, "prev_action"):
            delattr(self, "prev_action")
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs(), {}
```

---

## Mobile Deployment & Core ML Conversion
To run natively on iOS via Swift, the exported TensorFlow SavedModel (`192x192x3`) was converted into an Apple Core ML package (`.mlpackage`) using `coremltools`:

```python
import coremltools as ct

saved_model_dir = "exports/best_saved_model_split"

model = ct.convert(
    saved_model_dir,
    convert_to="mlprogram",
    inputs=[ct.TensorType(name="images", shape=(1, 192, 192, 3))]
)

output_path = "exports/MotherFlutter.mlpackage"
model.save(output_path)

print(f"Successfully converted to Core ML! Saved to: {output_path}")
```

```
