

# 🧍‍♂️ YOLOv8-Pose Real-time Pose Detection System

[English](README.en-US.md) · [简体中文](README.md)

Current development version: **v1.3.0**

<p align="center">
  <a href="https://github.com/aaron888hacker/-yolov8-/stargazers"><img src="https://img.shields.io/github/stars/aaron888hacker/-yolov8-?style=flat-square&logo=github" alt="Stars"/></a>
  <a href="https://github.com/aaron888hacker/-yolov8-/releases/latest"><img src="https://img.shields.io/github/v/release/aaron888hacker/-yolov8-?style=flat-square" alt="Latest release"/></a>
  <img src="https://img.shields.io/badge/python-3.8%2B-blue?style=flat-square&logo=python" alt="Python 3.8+"/>
  <img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="MIT License"/>
  <a href="https://github.com/aaron888hacker/-yolov8-/actions/workflows/daily-check.yml"><img src="https://github.com/aaron888hacker/-yolov8-/actions/workflows/daily-check.yml/badge.svg" alt="Code check"/></a>
</p>

<p align="center"><strong>Out-of-the-box YOLOv8-Pose posture GUI</strong><br/>Detects 17 keypoints from images, videos, or a live camera and labels normal sitting, head bowing, slouching, and left/right tilt</p>

> **Why star it?** No training and no GPU required — install the dependencies and run. Angle math, skeleton drawing, multi-person handling, and Chinese labels live in `src/pose_logic.py` and `src/main.py`, with unit tests. If it saves you a day of environment setup and threshold tuning, a star is the best way to say thanks.

## ⚡ Quick Start

```bash
pip install -r requirements.txt
python src/main.py
```

> Python 3.8+. The model and fonts are resolved relative to the repository root, so you can launch from any working directory.

![Interface preview](interface.png)

> Interface illustration (older layout). The current version uses a dark dashboard layout with metric tiles and posture progress bars; the running app is authoritative.

---

## 📌 Features

- 🖼️ **Multiple Input Sources**: Images, cameras, local video files (.mp4/.avi/.mov)
- 🧠 **High-Accuracy Pose Estimation**: Based on YOLOv8-pose, supports 17 COCO keypoints
- 🎯 **Fine-grained Sitting Posture Analysis**:
  - Normal sitting posture
  - Head bowing (neck bending angle)
  - Slouching/Hunchback (torso forward tilt angle)
  - Left tilt / Right tilt (shoulder height difference)
- 🖥️ **Polished GUI**: dark dashboard with a two-column card layout, live person/posture/FPS/inference tiles, posture progress bars, custom rounded buttons and sliders, and snapshot export (Ctrl+S)
- 🚀 **Real-time Performance**: videos play at their native frame rate; camera mode is frame-rate limited
- 👥 **Multi-person Detection**: Supports simultaneous recognition and annotation of multiple humans in the frame

---

## 📦 Installation & Dependencies

### Environment Requirements
- Python 3.8 or higher
- Anaconda or a virtual environment is recommended

### Installation Steps

1. **Clone the Repository**
   ```bash
   git clone https://github.com/aaron888hacker/-yolov8-.git
   cd -yolov8-
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   `requirements.txt` contents:
   ```
   ultralytics>=8.0.0
   opencv-python>=4.5.0
   numpy>=1.21.0
   Pillow>=9.0.0
   ```

3. **Download Pre-trained Model**  
   Place `yolov8n-pose.pt` (or `yolov8s-pose.pt` / `yolov8m-pose.pt`) in the project root directory.  
   Download link: [Ultralytics Assets](https://github.com/ultralytics/assets/releases)

---

## 🚀 Quick Start

1. **Run the GUI**
   ```bash
   python src/main.py
   ```

   > Run from the repository root so the relative paths of `yolov8n-pose.pt` and `times.ttf` resolve.

2. **Load Model**: Click `Load Model` and wait for the "Model loaded" prompt.

3. **Select Input Source**:
   - **Image**: `Open Image` → Select an image containing a person
   - **Video File**: `Open Video` → Select a .mp4/.avi file
   - **Camera**: `Start Camera` → Open the default camera

4. **Adjust Thresholds** (takes effect in real-time):
   - `Conf`: Detection confidence (lowering it can detect smaller/blurred humans)
   - `Tilt thresh`: Sensitivity for body tilt judgment
   - `Hunch (°)`: Hunchback angle threshold (values above this are judged as hunchback)
   - `Bowed (°)`: Head bowing angle threshold (values above this are judged as head bowing)

5. **Stop**: Click `Stop` to close the current video/camera.

---

## ⚙️ Configuration & Customization

### Change Default Model
Modify `DEFAULT_MODEL` near the top of `src/main.py`:
```python
DEFAULT_MODEL = ROOT / 'yolov8m-pose.pt'   # Use medium model to improve accuracy
```

### Improve Small Object Detection
Increase `imgsz` in `model.predict` inside `YOLOv8Pose.process_frame` (`src/main.py`):
```python
results = self.model.predict(..., imgsz=1280)  # Default is 640
```
> Note: Higher resolution will increase GPU/CPU load.

### Add New Pose Categories
Modify `analyze_pose` / `determine_base_pose` in `src/pose_logic.py`, and update `tests/test_pose_logic.py`.

### Enable Chinese Labels
Labels are already drawn with PIL and the bundled CJK fonts; no extra configuration is required. If a font is missing, the app falls back to a system font or Pillow's default font.

---

## 📂 File Structure

```
.
├── src/
│   ├── main.py            # GUI, model wrapper, drawing
│   ├── pose_logic.py      # Pure pose/angle logic (unit-testable)
│   └── __init__.py
├── tests/
│   └── test_pose_logic.py # Angle/posture unit tests
├── debug_pose.py          # Pose feature debugging script
├── yolov8n-pose.pt        # Pre-trained model
├── requirements.txt       # Dependencies (with upper bounds)
├── times.ttf / STSONG.TTF # CJK fonts
├── res.json               # Sample detection output
├── docs/index.html        # GitHub Pages landing page
├── .github/workflows/     # Syntax checks + unit tests
├── README.md              # Chinese README
└── README.en-US.md        # English README (this file)
```

---

## 📊 Pose Labels Explanation

| Label (English)        | Meaning           | Judgment Criteria                     |
|-------------------|----------------|-----------------------------|
| standing          | Standing          | Knees straight, hips higher than knees       |
| sitting           | Sitting (Standard)    | Knees bent, hips higher than knees       |
| sitting_low       | Low sitting         | Knees bent and positioned low          |
| leaning           | Slight bend/Leaning      | Knee angle between 125°~160°       |
| normal sitting    | Normal sitting       | Sitting posture with all angles within normal range      |
| bowed head        | Head bowing          | Neck bending angle > threshold          |
| hunchback         | Hunchback/Slouching          | Torso forward tilt angle > threshold          |
| left tilt         | Body left tilt     | Right shoulder higher than left shoulder                |
| right tilt        | Body right tilt     | Left shoulder higher than right shoulder                |
| squat             | Squat          | Knee angle < 90°             |
| unknown           | Unable to determine       | Keypoint confidence insufficient            |

---

## 🧪 Running Tests

```bash
python -m unittest discover -s tests -v
# or
pytest -q
```

The tests only use the standard library; no model or camera is required.

---

## 🧪 Test Environment

- OS: Windows 10/11, macOS 13+, Ubuntu 20.04
- Python: 3.10 / 3.11
- GPU: NVIDIA RTX 3060 (Optional, runs on CPU as well)
- Camera: Standard USB camera / Laptop built-in camera

---

## 🤝 Contributing Guidelines

Issues and Pull Requests are welcome. If you wish to add new features (e.g., posture logging, alert notifications, etc.), please open an Issue for discussion first.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) – Provides powerful pose estimation models
- [OpenCV](https://opencv.org/) – Image processing
- [Pillow](https://python-pillow.org/) – Image display

---
## Star History

<a href="https://www.star-history.com/?repos=aaron888hacker%2F-yolov8-&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=aaron888hacker/-yolov8-&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=aaron888hacker/-yolov8-&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=aaron888hacker/-yolov8-&type=date&legend=top-left" />
 </picture>
</a>

## 📝 Changelog

### v1.3.0

- Upgraded the GUI to a dark dashboard theme: rounded cards, hand-drawn pose-skeleton logo, and a model-status pill
- Custom rounded buttons (hover/pressed/disabled), segmented device selector (Auto/CPU/GPU), and rounded sliders (colored progress, value badge, arrow-key nudging)
- Top metric tiles for person count, posture state, FPS, and inference time
- Threshold progress bars for neck/torso angles and shoulder tilt below the viewer, turning amber/red when exceeded
- Improved annotations: translucent rounded boxes, outlined skeleton lines, layered keypoints, rounded Chinese labels
- Scrollable sidebar so all settings remain reachable in small windows; long text auto-scales or truncates
- Added Ctrl+S snapshot shortcut (also ⌘S on macOS)
- Pose algorithm, model, and posture labels are unchanged

### v1.2.0

- Added video-file input (images, videos, and cameras are all supported)
- Fixed upright sitting/standing being mislabeled as slouching or head bowing (angles are now measured from the vertical axis)
- Fixed left/right tilt labels being reversed relative to the shoulder-height difference
- Extended confidence checks to ears, shoulders, and hips to reduce false labels
- Redesigned the GUI: two-column layout, live threshold values, FPS/inference time/person count, snapshot export
- Camera/video worker now communicates through a queue instead of touching Tk variables off-thread
- Image loading supports non-ASCII paths and EXIF orientation
- Model/font paths resolve relative to the repository root, so the app works from any working directory
- Added dependency upper bounds, unit tests, and CI coverage

---

## 🔗 Related Projects

- [DeepSeek-web2api](https://github.com/aaron888hacker/DeepSeek-web2api) — OpenAI / Anthropic compatible API for DeepSeek Chat, with streaming, reasoning, and function calling.

## 📧 Contact

For questions or suggestions, please provide feedback via [GitHub Issues](https://github.com/aaron888hacker/-yolov8-/issues).

---

**⭐ If this project is helpful to you, please consider giving it a Star!**
