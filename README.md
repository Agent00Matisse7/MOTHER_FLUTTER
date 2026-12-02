<div align="center">

![MuJoCo Monarch Butterfly Simulation](https://github.com/user-attachments/assets/ae9d8cd4-5b92-4e8e-8213-de67a61c5039)

# MOTHER🦋FLUTTER

**Monarch butterfly (*Danaus plexippus*) detection, physics, and reinforcement-learning flight simulation**

![status](https://img.shields.io/badge/status-prototype_v0.4-orange)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

*Work in progress (`v0.4`): articulated Monarch multi-body rig in MuJoCo (untextured mesh, 4-DOF wing actuators). Last updated 11/29/2026.*

</div>

---

## Why this exists

I have loved butterflies since I was a kid, learning their names while playing in my grandmother's yard. I still have that curiosity about **lepidopterology**.

In April 2026 I expanded from on-device species recognition into full-stack computational modeling of the Monarch. MOTHER FLUTTER combines three pieces:

| Piece | What it does | Stack |
| :--- | :--- | :--- |
| **Data** | Builds a large Monarch detection dataset with teacher-student pseudo-labeling | YOLOv8, PyTorch (MPS) |
| **Detection** | Real-time Monarch detection from webcam or screen capture | Ultralytics, OpenCV, `mss` |
| **Flight sim** | Quasi-steady aerodynamics plus PPO control of an articulated Monarch | MuJoCo, Gymnasium, Stable-Baselines3 |

---

## Results so far

### Flight simulation (`v0.4`)

| Metric | Value | Notes |
| :--- | :--- | :--- |
| Algorithm | PPO (Stable-Baselines3) | CPU, `mjpython simulatorDp.py` |
| Throughput | ~3,308 FPS | 301,056 timesteps in 90 s (147 iterations) |
| Mean episode length | 392 steps | Constant across the run (see [Known issues](#known-issues)) |
| Mean episode reward | 863 | Constant across the run |
| Value loss | 1,170 → 0.0397 | `explained_variance = 1.0` |

### Detection

| Metric | Value |
| :--- | :--- |
| mAP@50 | _TBD_ |
| mAP@50-95 | _TBD_ |
| Precision / Recall | _TBD_ |
| Validation set | Hand-verified, separate from pseudo-labeled train split |

> Detector metrics and example detections will be added once evaluation is run on the held-out validation split.

---

## Quickstart

```bash
git clone https://github.com/Agent00Matisse7/MOTHER_FLUTTER.git
cd MOTHER_FLUTTER
pip install -r requirements.txt
```

Core dependencies: `ultralytics`, `opencv-python`, `mss`, `gymnasium`, `mujoco`, `stable-baselines3`, `coremltools`, `pyyaml`.

Run the live detector:

```bash
python flutter_doppelganger.py        # choose 1 = webcam, 2 = 800x800 screen region
```

Train the flight policy (macOS: use `mjpython` for the viewer):

```bash
mjpython simulatorDp.py
```

---

## Repo layout

```
MOTHER_FLUTTER/
├── data/                    # YAML configs (datasets hosted externally)
├── Pre-Flutter/             # Sanitized raw images (>4 GB; external link coming soon)
├── train_teacher.py         # Step 1: teacher model + streamed auto-labeling
├── master.py                # Step 2-3: label consolidation + master training
├── flutter_doppelganger.py  # Live inference (camera / screen capture)
├── lift.py                  # Lift feasibility calculator
├── butterfly.xml            # MuJoCo articulated Monarch model
├── Flight_DAnaus.py         # Aerodynamics + Gymnasium environment
├── simulatorDp.py           # PPO training entry point
└── requirements.txt
```

> Adjust file names to match your repo. `simulatorDp.py` should import the environment from `Flight_DAnaus.py` so each script has one clear job.

---

## 1. Data: teacher-student pseudo-labeling

Hand-drawing tens of thousands of boxes was not realistic, so I built a pipeline on an Apple Silicon M4 Pro (24 GB) using PyTorch Metal (`mps`):

1. **Train the teacher.** YOLOv8 Nano trained on a hand-verified seed dataset.
2. **Auto-label in a stream.** 85,000+ unannotated youtube video frames butterfly images pass through the teacher with `stream=True`, writing YOLO `.txt` labels without overflowing RAM.
3. **Train on the master set.** `master.py` merges label folders, writes `auto_monarch.yaml` with a separate hand-verified validation split, and trains at `640x640`, batch 32.

Key idea (full code in [`train_teacher.py`](train_teacher.py)):

```python
results = teacher.predict(
    source="data/unlabeled_butterflies/<species_folder>",
    save_txt=True, conf=0.5, device="mps",
    stream=True,           # generator: constant memory use
)
for i, r in enumerate(results):
    if i % 100 == 0:
        print(f"Processed {i} images...")
```

**Dataset notes**

- Ultralytics auto-increments run names (`v1`, `v12`, ...), so the loaded weights path may differ from the `name=` used at training time. Use `exist_ok=True` with fixed names for reproducibility.

---

## 2. Detection: real-time validation

Before iOS deployment, the weights were benchmarked locally with OpenCV in two modes: live webcam, and an `800x800` screen-capture region via `mss`. See [`flutter_doppelganger.py`](flutter_doppelganger.py).

```python
model = YOLO("monarch_teacher/v12/weights/best.pt")
results = model.predict(frame, conf=0.3, device="mps", verbose=False)
cv2.imshow("Flutter Doppelgänger", results[0].plot())
```

The CoreML/iOS export (`coremltools`) is planned for documentation in a later release.

---

## 3. Flight simulation

### Inputs from real anatomy

| Parameter | Value |
| :--- | :--- |
| Total wing area | 0.003336 m² |
| Mass (male / female) | 0.56 g / 0.53 g |
| Air density | 1.225 kg/m³ |

### Components

- **Rig ([`butterfly.xml`](butterfly.xml)).** Free-joint thorax, eyes, face, legs, and articulated left/right forewings and hindwings, driven by four position actuators: `act_left_flap`, `act_right_flap`, `act_left_twist`, `act_right_twist`.
- **Quasi-steady aerodynamics ([`Flight_DAnaus.py`](Flight_DAnaus.py)).** Dynamic pressure `q = ½ρv²`, angle of attack, downstroke leading-edge-vortex lift boost, induced drag, body drag, and rotational damping.
- **PPO control ([`simulatorDp.py`](simulatorDp.py)).** A sinusoidal flap/supination bias plus learned residuals from the policy, targeting altitude, orientation, and forward speed.

### Lift feasibility check ([`lift.py`](lift.py))

```python
def lift_force(cl, v, rho=1.225, area=0.003336):
    return 0.5 * rho * v**2 * area * cl

check_flight_feasibility(cl=1.5, v=2.0, sex="female")
# -> {"lift_N": ..., "weight_N": ..., "feasible": ...}
```

### Flapping frequency

The flap phase advances `0.15 rad` per environment step, and each step is one `0.002 s` physics step. That gives about `75 rad/s`, or roughly **12 Hz**. (An earlier draft of this README listed 8-10 Hz.) The wing joint's natural frequency with `kp=15` and `armature=0.01` is lower, so the drive is above resonance and commanded amplitude may not be reached.

---

## Known issues

These are open, and I would rather list them than hide them.

**Flight sim**

- **Constant 392 steps / 863 reward.** This suggests the same termination condition fires every episode regardless of policy, plausibly free-fall plus a tumble. Next step: log which condition terminates (height, uprightness, distance).
- **Aerodynamics units and frames.** `flap_velocity` is angular (rad/s) but is used as a linear velocity, and force frames are mixed (local vs. world) before writing to `xfrc_applied`. Fix: multiply by radius to the wing's center of pressure and keep all forces in the world frame.
- **Actuator strength.** `forcerange="-1 1"` (about 1 N) is roughly 200x a butterfly's weight (about 5 mN). Needs rescaling.
- **Mass.** Mixed `mass=` and `density=` geoms mean total mass may not equal 0.53-0.56 g. Verify with `model.body_mass.sum()`.
- **Reward shaping.** Positive per-step reward lets the policy farm survival time. Add a termination penalty and a hover/lift-specific term.
- **Seeding.** `reset()` should use `self.np_random` so the `seed` argument takes effect.

**Detection**

- **Possible class contamination.** Some pseudo-label source folders contain other species (for example `adonis`). If every detection is labeled `monarch`, the model learns "butterfly," not "Monarch." Fix: filter by species, add other species as negatives, or use multi-class labels.
- **Pseudo-label ceiling.** The student cannot exceed the teacher, and detections below `conf=0.5` become background training signal.
- **Consolidation safety.** `master.py` copies labels only. Filename collisions across folders overwrite silently, and image/label pairing should be verified.

---

## Roadmap

- [ ] Fix aerodynamics frames and units; rescale actuator force range
- [ ] Log termination reasons; add termination penalty and hover reward
- [ ] Verify total mass; match flap frequency to the target band
- [ ] Species-aware relabeling and multi-class detector
- [ ] Publish detector metrics and example detections (before/after GIF)
- [ ] Add flight demo GIF (even a failing one)
- [ ] CoreML/iOS export walkthrough
- [ ] Pinned `requirements.txt`, tests, and CI
- [ ] Textured mesh and wing-flexibility model

---

## Contributing

Issues and pull requests are welcome, especially from people with aerodynamics, entomology, or RL experience.

## Credits

- Images: Youtube Video frames extraxted https://www.youtube.com/watch?v=Mei1seyFVhU&t=14090s&pp=ygUYbWFyY2hjaCBidXR0ZWZpZXMgZmx5aW5n 
- Tools: [Ultralytics](https://github.com/ultralytics/ultralytics), [MuJoCo](https://github.com/google-deepmind/mujoco), [Gymnasium](https://github.com/Farama-Foundation/Gymnasium), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
- Monarch Butterfly model (v0.5): "Monarch Butterfly" (https://skfb.ly/on6yB) by dudecon is licensed under Creative Commons Attribution (http://creativecommons.org/licenses/by/4.0/).

## License

Code is released under the MIT License (add a `LICENSE` file). Datasets and 3D meshes carry their own terms; see their sources above.
