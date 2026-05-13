

from __future__ import annotations

import os
import sys
import random
import shutil
from dataclasses import dataclass, field
from linecache import cache
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from mss import mss
from ultralytics import YOLO
import pyttsx3
import subprocess

MAC_SAY_VOICE = "Daniel"
MAC_SAY_RATE = "145"
MAC_SAY_PITCH = "240"
def speak_text_pyttsx3(text):
    if engine:
        try:
            text_to_speak = str(text).replace('**', ' to the power of ').replace('*', ' times ')
            engine.say(text_to_speak)
            engine.runAndWait()
        except Exception as e:
            print(f"Error with pyttsx3: {e}")
            print(text)
    else:
        print(text)
def speak_text_mac_say(text):
    """Standardized TTS for macOS."""
    clean_text = text.replace('"', '').replace("'", "")
    subprocess.call(['say', clean_text])



try:
    engine = pyttsx3.init()
    voices = engine.getProperty("voices")
    found_voice = False
    for voice in voices:
        if MAC_SAY_VOICE in voice.id or "english" in voice.name.lower():
            engine.setProperty("voice", voice.id)
            found_voice = True
            break
    if not found_voice and voices:
        engine.setProperty("voice", voices[0].id)
    engine.setProperty("rate", 150)
    print("Initialized pyttsx3 TTS engine")
except Exception as e:
    print(f"Error initializing pyttsx3: {e}")
    engine = None


# Configuration

@dataclass
class ProjectEntry:
    """One raw-image source paired with its class label."""
    name: str          # PycharmProjects sub-folder
    class_name: str    # YOLO class label

    @property
    def raw_image_dir(self) -> Path:
        return Path.home() / "PycharmProjects" / self.name / "raw_images"


@dataclass
class Config:
    """Central configuration built from user input.
        To complete configuration list, hit "Enter" for next Folder name & Class Label  """
    output_project: str
    entries: list[ProjectEntry]

    base_dir: Path = field(init=False)
    yaml_path: Path = field(init=False)
    device: str = field(init=False)

    def __post_init__(self) -> None:
        self.base_dir = (
            Path.home() / "PycharmProjects" / self.output_project / "dataset"
        )
        self.yaml_path = self.base_dir / "data.yaml"
        self.device = (
            "mps"  if torch.backends.mps.is_available()  else
            "cuda" if torch.cuda.is_available()           else
            "cpu"
        )

    @property
    def class_names(self) -> list[str]:
        """Ordered, deduplicated class list (preserves first-seen order)."""
        seen: dict[str, None] = {}
        for e in self.entries:
            seen.setdefault(e.class_name, None)
        return list(seen)

    def class_index(self, class_name: str) -> int:
        return self.class_names.index(class_name)


    # Interactive builder


    @classmethod
    def from_user_input(cls) -> "Config":
        print("\n── YOLO Pipeline Setup ──────────────────────────────────────")

        output_project = _prompt("Output project folder name", "my_yolo_project")

        try:
            n = int(_prompt("Number of source projects (folders)", "1"))
            if n < 1:
                raise ValueError
        except ValueError:
            sys.exit(speak_text_mac_say("❌  Please enter a positive integer for the project count."))

        entries: list[ProjectEntry] = []
        for i in range(1, n + 1):
            print(f"\n  ── Project {i}/{n} ──")
            name       = _prompt(f"  Folder name #{i} (under ~/PycharmProjects)")
            class_name = _prompt(f"  Class label  #{i} (e.g. 'Butterfly')")
            if not name or not class_name:
                sys.exit("❌  Folder name and class label must not be empty.")
            entries.append(ProjectEntry(name=name, class_name=class_name))

        print("\n────────────────────────────────────────────────────────────\n")
        return cls(output_project=output_project, entries=entries)


# Pipeline stages

class AutomatedSystem:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.best_weight_path: Path | None = None

    # Stage 1

    def stage1_create_yaml(self) -> None:
        self.cfg.base_dir.mkdir(parents=True, exist_ok=True)
        yaml_dict = {
            "path":  str(self.cfg.base_dir),
            "train": "train/images",
            "val":   "val/images",
            "names": {i: n for i, n in enumerate(self.cfg.class_names)},
        }
        with open(self.cfg.yaml_path, "w") as fh:
            yaml.safe_dump(yaml_dict, fh, default_flow_style=False)
        print(f"––––––––––––––––––––––––––––––––––––––YAML written → {self.cfg.yaml_path}")
        print(f"––––––––––––––––––––––––––––––––––––––Classes: {self.cfg.class_names}")

    # Stage 2

    def stage2_autolabel_and_split(
        self,
        confidence: float = 0.05,
        val_ratio:  float = 0.20,
    ) -> None:
        for split in ("train", "val"):
            (self.cfg.base_dir / split / "images").mkdir(parents=True, exist_ok=True)
            (self.cfg.base_dir / split / "labels").mkdir(parents=True, exist_ok=True)

        detector = YOLO("yolov8m.pt")

        for entry in self.cfg.entries:
            class_idx = self.cfg.class_index(entry.class_name)
            raw_dir   = entry.raw_image_dir

            if not raw_dir.is_dir():
                print(f"––––––––––––––––––––––––––––––––––––––Skipping '{entry.name}': directory not found ({raw_dir})")
                continue

            img_paths = [
                p for p in raw_dir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ]
            if not img_paths:
                speak_text_mac_say(f"⚠️WARNING: Skipping '{entry.name}': no images found.")
                continue

            print(f"\n––––––––––––––––––––––––––––––––––––––Auto-labeling '{entry.name}' → class [{class_idx}] '{entry.class_name}'"
                  f"  ({len(img_paths)} images)")

            for img_path in img_paths:
                result = detector.predict(str(img_path), conf=confidence, verbose=False)[0]
                split  = "val" if random.random() < val_ratio else "train"

                safe_name = f"{entry.name.replace(' ', '_')}_{img_path.name}"
                shutil.copy2(img_path, self.cfg.base_dir / split / "images" / safe_name)
                label_path = self.cfg.base_dir / split / "labels" / (Path(safe_name).stem + ".txt")

                with open(label_path, "w") as lf:
                    if result.boxes:
                        for box in result.boxes:
                            cx, cy, w, h = box.xywhn[0].tolist()
                            lf.write(f"{class_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                    else:
                        # Fallback: full-image box
                        lf.write(f"{class_idx} 0.5 0.5 0.8 0.8\n")

        print("\n–––––––––––––––––––Auto-labeling complete.–––––––––––––––––––")

    # Stage 3
    speak_text_mac_say('\n Starting YOLO Training, after self entered project name, number of folders, folder names, and class names. I will alert you Matisse after training is completed. ')
    def stage3_train(
        self,
        epochs:     int = 100,
        img_size:   int = 640,
        batch_size: int = 8,
    ) -> None:
        model = YOLO("yolov8s.pt")
        model.train(
            data=str(self.cfg.yaml_path),
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            device=self.cfg.device,
            workers=2,
            project="runs/train",
            name=self.cfg.output_project,
            exist_ok=True,
            pretrained=True,
            optimizer="auto",
            cache = False, # Saved Ram usage
            verbose=True,
        )
        self.best_weight_path = (
            Path("runs") / "train" / self.cfg.output_project / "weights" / "best.pt"
        )
        print(f"\n–––––––––––––––––––Training complete.  Best weights → {self.best_weight_path}–––––––––––––––––––")
        speak_text_mac_say(f"Training complete, Matisse, Please test  {self.best_weight_path} path, for accuracy. ")

    # ── Stage 4 ────────────────────────────────────────────────────────────

    def stage4_inference_demo(self) -> None:
        weight_path = self._resolve_weights()
        if weight_path is None:
            print("–––––––––––––––––––No checkpoint found – skipping demo.–––––––––––––––––––")
            return

        model = YOLO(str(weight_path))
        print(f"\n–––––––––––––––––––Running inference with: {weight_path}–––––––––––––––––––")

        MENU = (
            "\n🔎  Inference mode:\n"
            "  1 – Webcam\n"
            "  2 – Screen capture\n"
            "  q – Quit\n"
            "› "
        )
        handlers = {"1": self._run_webcam, "2": self._run_screen_capture}

        while True:
            choice = input(MENU).strip().lower()
            if choice == "q":
                break
            handler = handlers.get(choice)
            if handler:
                handler(model)
            else:
                print("Invalid choice – try 1, 2, or q.")

    # ── Inference helpers ───────────────────────────────────────────────────

    def _resolve_weights(self) -> Path | None:
        if self.best_weight_path and self.best_weight_path.is_file():
            return self.best_weight_path
        candidates = list(Path("runs").rglob("weights/best.pt"))
        return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None

    def _run_webcam(self, model: YOLO) -> None:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("–––––––––––––––––––Cannot open webcam.–––––––––––––––––––")
            return
        print("  Webcam running – press Q to stop.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            annotated = model(frame, conf=0.5)[0].plot()
            cv2.imshow("Webcam – YOLO", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()

    def _run_screen_capture(self, model: YOLO) -> None:
        print(speak_text_mac_say("–––––––––––––––––––Screen capture running – press the Q key, to stop.–––––––––––––––––––"))
        with mss() as sct:
            monitor = sct.monitors[1]
            while True:
                frame = cv2.cvtColor(np.array(sct.grab(monitor)), cv2.COLOR_BGRA2BGR)
                annotated = model(frame, conf=0.5)[0].plot()
                cv2.imshow("Screen – YOLO", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        cv2.destroyAllWindows()


# Helpers
def _prompt(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value  = input(f"{label}{suffix}: ").strip()
    return value or default


# Entry point

def main() -> None:
    cfg    = Config.from_user_input()
    system = AutomatedSystem(cfg)

    system.stage1_create_yaml()
    system.stage2_autolabel_and_split()
    system.stage3_train()
    system.stage4_inference_demo()


if __name__ == "__main__":
    main()