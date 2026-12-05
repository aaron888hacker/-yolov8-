"""YOLOv8-Pose 实时姿态 / 坐姿检测 GUI.

运行方式（在仓库根目录）：
    python src/main.py

相比旧版的主要变化：
- 支持图片、视频文件、摄像头三种输入
- 姿态逻辑拆分到 pose_logic.py，修复角度与左右侧倾判断
- 工作线程不再直接访问 Tk 变量，改为队列 + 主线程轮询
- 支持中文路径、EXIF 方向、Pillow 10+
- 新增 FPS / 推理耗时 / 人数 / 角度指标 / 截图保存
"""
from __future__ import annotations

import queue
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk

ROOT = Path(__file__).resolve().parent.parent
APP_TITLE = "YOLOv8-Pose 坐姿识别"
APP_VERSION = "1.2.0"
DEFAULT_MODEL = ROOT / "yolov8n-pose.pt"

try:  # python src/main.py
    from .pose_logic import analyze_pose, format_metrics
except ImportError:  # python src/main.py / 直接导入
    from pose_logic import analyze_pose, format_metrics

# ---------------------------------------------------------------- 主题
BG = "#f1f5f9"
CARD = "#ffffff"
BORDER = "#e2e8f0"
TEXT = "#0f172a"
MUTED = "#64748b"
ACCENT = "#2563eb"
ACCENT_DARK = "#1d4ed8"
HEADER_BG = "#0f172a"
HEADER_MUTED = "#94a3b8"
SUCCESS = "#15803d"
WARNING = "#b45309"
DANGER = "#b91c1c"
VIEWER_BG = "#0b1220"

SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (12, 14), (13, 15), (14, 16),
]

LABEL_RGB = {
    "正常坐姿": (22, 163, 74),
    "低头": (217, 119, 6),
    "驼背": (217, 119, 6),
    "左侧斜": (220, 38, 38),
    "右侧斜": (220, 38, 38),
    "未知": (100, 116, 139),
    "坐姿(关键点不足)": (100, 116, 139),
}
DEFAULT_LABEL_RGB = (37, 99, 235)

try:
    RESAMPLE = Image.Resampling.BILINEAR
except AttributeError:  # Pillow < 9.1
    RESAMPLE = Image.BILINEAR


def _kp_conf(keypoint) -> float:
    return float(keypoint[2]) if len(keypoint) > 2 else 1.0


def _pick_ui_font() -> str:
    available = set(tkfont.families())
    for name in (
        "PingFang SC",
        "Microsoft YaHei UI",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "Helvetica Neue",
        "Segoe UI",
    ):
        if name in available:
            return name
    return "TkDefaultFont"


def _resolve_font_path() -> Optional[str]:
    candidates = [
        ROOT / "times.ttf",
        ROOT / "STSONG.TTF",
        Path("/System/Library/Fonts/STHeiti Light.ttc"),
        Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return None


def read_image_bgr(path) -> Optional[np.ndarray]:
    """读取图片，兼容中文路径并应用 EXIF 方向。"""
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if raw.size == 0:
        return None
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        return None
    try:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil = ImageOps.exif_transpose(Image.fromarray(rgb))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        return image


def resolve_device(choice: str):
    """把 UI 选项解析成 ultralytics 的 device 参数。"""
    if choice == "CPU":
        return "cpu"
    if choice == "GPU":
        return 0
    try:
        import torch

        if torch.cuda.is_available():
            return 0
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def device_label(device) -> str:
    if device == 0 or (isinstance(device, str) and device.isdigit()):
        return "GPU"
    if device == "mps":
        return "MPS"
    return "CPU"


class YOLOv8Pose:
    """模型封装：加载一次，之后逐帧推理 + 绘制。"""

    def __init__(self, model_path, device="cpu", conf=0.25, iou=0.7):
        self.model_path = str(model_path)
        if not Path(self.model_path).exists():
            raise FileNotFoundError("找不到模型文件：%s" % self.model_path)
        from ultralytics import YOLO

        self.model = YOLO(self.model_path)
        self.device = device
        self.conf = float(conf)
        self.iou = float(iou)
        self.font_path = _resolve_font_path()
        self._font_cache: Dict[int, ImageFont.FreeTypeFont] = {}

    def _font(self, size: int):
        if size not in self._font_cache:
            try:
                if self.font_path:
                    self._font_cache[size] = ImageFont.truetype(self.font_path, size)
                else:
                    self._font_cache[size] = ImageFont.load_default()
            except Exception:
                self._font_cache[size] = ImageFont.load_default()
        return self._font_cache[size]

    def process_frame(
        self,
        frame: np.ndarray,
        conf: float,
        iou: float,
        tilt_threshold: float,
        torso_threshold: float,
        neck_threshold: float,
    ) -> Tuple[np.ndarray, int, List]:
        results = self.model.predict(
            source=frame,
            conf=float(conf),
            iou=float(iou),
            device=self.device,
            verbose=False,
        )
        if not results:
            return frame.copy(), 0, []
        result = results[0]
        if result.keypoints is None or result.boxes is None or len(result.boxes) == 0:
            return frame.copy(), 0, []

        boxes = result.boxes.xyxy.cpu().numpy()
        keypoints = result.keypoints.data.cpu().numpy()
        count = min(len(boxes), len(keypoints))
        analyses = []
        for index in range(count):
            analyses.append(
                analyze_pose(
                    keypoints[index],
                    tilt_threshold=tilt_threshold,
                    torso_threshold=torso_threshold,
                    neck_threshold=neck_threshold,
                )
            )
        annotated = self._draw(frame.copy(), boxes[:count], keypoints[:count], analyses)
        return annotated, count, analyses

    def _draw(self, frame: np.ndarray, boxes, keypoints, analyses) -> np.ndarray:
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil)
        font_size = max(16, min(34, int(min(width, height) / 32)))
        font = self._font(font_size)

        for index, analysis in enumerate(analyses):
            x1, y1, x2, y2 = [int(round(value)) for value in boxes[index]]
            x1 = max(0, min(width - 1, x1))
            y1 = max(0, min(height - 1, y1))
            x2 = max(0, min(width - 1, x2))
            y2 = max(0, min(height - 1, y2))
            color = LABEL_RGB.get(analysis.label, DEFAULT_LABEL_RGB)

            draw.rounded_rectangle((x1, y1, x2, y2), radius=8, outline=color, width=3)

            person = keypoints[index]
            for start, end in SKELETON:
                if _kp_conf(person[start]) >= 0.5 and _kp_conf(person[end]) >= 0.5:
                    draw.line(
                        (
                            float(person[start][0]),
                            float(person[start][1]),
                            float(person[end][0]),
                            float(person[end][1]),
                        ),
                        fill=(56, 189, 248),
                        width=2,
                    )
            for keypoint in person:
                if _kp_conf(keypoint) >= 0.5:
                    x, y = float(keypoint[0]), float(keypoint[1])
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(34, 197, 94))

            text = analysis.label
            text_box = draw.textbbox((0, 0), text, font=font)
            text_width = text_box[2] - text_box[0]
            text_height = text_box[3] - text_box[1]
            label_x = max(0, min(x1, width - text_width - 14))
            label_y = y1 - text_height - 12
            if label_y < 0:
                label_y = y1 + 4
            label_y = min(label_y, height - text_height - 12)
            draw.rounded_rectangle(
                (label_x, label_y, label_x + text_width + 14, label_y + text_height + 10),
                radius=6,
                fill=color,
            )
            draw.text((label_x + 7, label_y + 4), text, font=font, fill=(255, 255, 255))

        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


class PoseGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1160x820")
        self.root.minsize(1020, 760)
        self.root.configure(bg=BG)
        self.font_family = _pick_ui_font()
        self.root.option_add("*Font", (self.font_family, 10))

        # 运行时状态
        self.pose_estimator: Optional[YOLOv8Pose] = None
        self.model_path = DEFAULT_MODEL
        self.video_running = False
        self.video_thread: Optional[threading.Thread] = None
        self.cap = None
        self._stop_event = threading.Event()
        self._busy = False
        self._loading = False
        self._last_frame: Optional[np.ndarray] = None
        self._last_frame_lock = threading.Lock()
        self._ui_queue: "queue.Queue" = queue.Queue()
        # 视频/摄像头帧走“只保留最新一帧”的槽位，避免高帧率下 UI 队列堆积。
        self._pending_frame = None
        self._pending_frame_lock = threading.Lock()
        self._poll_id = None
        self._resize_after_id = None
        self._fps = 0.0

        # 参数
        self.conf_var = tk.DoubleVar(value=0.25)
        self.iou_var = tk.DoubleVar(value=0.70)
        self.tilt_var = tk.DoubleVar(value=0.10)
        self.torso_var = tk.DoubleVar(value=20.0)
        self.neck_var = tk.DoubleVar(value=40.0)
        self.device_var = tk.StringVar(value="自动")
        self.source_var = tk.StringVar(value="未选择")
        self.status_var = tk.StringVar(value="就绪")
        self.fps_var = tk.StringVar(value="FPS --")

        self._vars = {
            "conf": self.conf_var,
            "iou": self.iou_var,
            "tilt": self.tilt_var,
            "torso": self.torso_var,
            "neck": self.neck_var,
        }
        self._settings = {key: var.get() for key, var in self._vars.items()}
        self._settings_lock = threading.Lock()
        self._value_labels: Dict[str, Tuple[tk.Label, str]] = {}

        self._setup_style()
        self._build_ui()
        self._sync_settings()
        self._refresh_controls()
        self._render_current()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.bind("<Escape>", lambda _event: self.stop_capture())
        self._poll_id = self.root.after(30, self._poll_ui)

    # ------------------------------------------------------------ 样式 / 布局
    def _setup_style(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TScale", background=CARD, troughcolor="#e2e8f0")
        style.configure("TCombobox", padding=4)

    def _button(self, parent, text, command, kind="secondary"):
        palette = {
            "primary": (ACCENT, "#ffffff", ACCENT_DARK, "#ffffff"),
            "secondary": ("#e2e8f0", TEXT, "#cbd5e1", TEXT),
            "success": ("#dcfce7", SUCCESS, "#bbf7d0", SUCCESS),
            "danger": ("#fee2e2", DANGER, "#fecaca", DANGER),
        }
        bg, fg, active_bg, active_fg = palette.get(kind, palette["secondary"])
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=active_bg,
            activeforeground=active_fg,
            disabledforeground="#94a3b8",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=(self.font_family, 10, "bold"),
            padx=10,
            pady=7,
        )

    def _make_card(self, parent, title):
        card = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="x", pady=(0, 10))
        tk.Label(
            card,
            text=title,
            bg=CARD,
            fg=TEXT,
            font=(self.font_family, 11, "bold"),
            anchor="w",
        ).pack(fill="x", padx=14, pady=(12, 4))
        body = tk.Frame(card, bg=CARD)
        body.pack(fill="x", padx=14, pady=(0, 12))
        body.grid_columnconfigure(0, weight=1)
        return body

    def _build_ui(self):
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(1, weight=1)

        header = tk.Frame(self.root, bg=HEADER_BG, height=92)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_propagate(False)
        header.grid_columnconfigure(0, weight=1)
        tk.Label(
            header,
            text=APP_TITLE,
            bg=HEADER_BG,
            fg="#ffffff",
            font=(self.font_family, 19, "bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=20, pady=(14, 0))
        tk.Label(
            header,
            text="实时姿态检测 · 坐姿分析 · 多人识别",
            bg=HEADER_BG,
            fg=HEADER_MUTED,
            font=(self.font_family, 10),
            anchor="w",
        ).grid(row=1, column=0, sticky="w", padx=22, pady=(2, 12))
        tk.Label(
            header,
            text="v" + APP_VERSION,
            bg=HEADER_BG,
            fg=HEADER_MUTED,
            font=(self.font_family, 9),
        ).grid(row=0, column=1, rowspan=2, sticky="e", padx=20)

        main = tk.Frame(self.root, bg=BG)
        main.grid(row=1, column=0, columnspan=2, sticky="nsew")
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(1, weight=1)

        sidebar = tk.Frame(main, bg=BG, width=336)
        sidebar.grid(row=0, column=0, sticky="ns", padx=(16, 0), pady=16)
        sidebar.grid_propagate(False)

        self._build_model_card(sidebar)
        self._build_source_card(sidebar)
        self._build_params_card(sidebar)

        viewer = tk.Frame(main, bg=BG)
        viewer.grid(row=0, column=1, sticky="nsew", padx=(12, 16), pady=16)
        viewer.grid_rowconfigure(0, weight=1)
        viewer.grid_columnconfigure(0, weight=1)
        self._build_viewer(viewer)

        status = tk.Frame(self.root, bg=HEADER_BG, height=30)
        status.grid(row=2, column=0, columnspan=2, sticky="ew")
        status.grid_propagate(False)
        tk.Label(
            status,
            textvariable=self.status_var,
            bg=HEADER_BG,
            fg="#cbd5e1",
            font=(self.font_family, 9),
            anchor="w",
        ).pack(side="left", padx=16)
        tk.Label(
            status,
            textvariable=self.fps_var,
            bg=HEADER_BG,
            fg="#cbd5e1",
            font=(self.font_family, 9),
            anchor="e",
        ).pack(side="right", padx=16)

    def _build_model_card(self, parent):
        body = self._make_card(parent, "模型")
        self.model_status = tk.Label(
            body,
            text="● 模型未加载",
            bg=CARD,
            fg=DANGER,
            font=(self.font_family, 10),
            anchor="w",
        )
        self.model_status.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

        self.load_btn = self._button(body, "加载模型", self.load_model, "primary")
        self.load_btn.grid(row=1, column=0, sticky="ew", padx=(0, 6))
        self.device_combo = ttk.Combobox(
            body,
            textvariable=self.device_var,
            values=("自动", "CPU", "GPU"),
            state="readonly",
            width=7,
        )
        self.device_combo.grid(row=1, column=1, sticky="e")
        tk.Label(
            body,
            text="自动优先 GPU / MPS，不可用回退 CPU",
            bg=CARD,
            fg=MUTED,
            font=(self.font_family, 9),
            anchor="w",
            wraplength=290,
            justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

    def _build_source_card(self, parent):
        body = self._make_card(parent, "输入源")
        self.source_label = tk.Label(
            body,
            text="当前：未选择",
            bg=CARD,
            fg=MUTED,
            font=(self.font_family, 9),
            anchor="w",
        )
        self.source_label.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

        body.grid_columnconfigure(1, weight=1)
        body.grid_columnconfigure(2, weight=1)
        self.btn_image = self._button(body, "打开图片", self.open_image, "primary")
        self.btn_image.grid(row=1, column=0, sticky="ew", padx=(0, 3), pady=2)
        self.btn_video = self._button(body, "打开视频", self.open_video, "primary")
        self.btn_video.grid(row=1, column=1, sticky="ew", padx=3, pady=2)
        self.btn_camera = self._button(body, "打开摄像头", self.open_camera, "primary")
        self.btn_camera.grid(row=1, column=2, sticky="ew", padx=(3, 0), pady=2)
        self.btn_snapshot = self._button(body, "保存截图", self.save_snapshot, "success")
        self.btn_snapshot.grid(row=2, column=0, sticky="ew", padx=(0, 3), pady=2)
        self.btn_stop = self._button(body, "停止", self.stop_capture, "danger")
        self.btn_stop.grid(row=2, column=1, columnspan=2, sticky="ew", padx=(3, 0), pady=2)

    def _build_params_card(self, parent):
        body = self._make_card(parent, "参数")
        specs = [
            ("conf", "置信度", self.conf_var, 0.10, 0.90, "{:.2f}"),
            ("iou", "IOU", self.iou_var, 0.30, 0.95, "{:.2f}"),
            ("tilt", "倾斜阈值", self.tilt_var, 0.02, 0.40, "{:.2f}"),
            ("torso", "驼背阈值", self.torso_var, 5.0, 60.0, "{:.0f}°"),
            ("neck", "低头阈值", self.neck_var, 10.0, 90.0, "{:.0f}°"),
        ]
        for index, (key, label, var, low, high, fmt) in enumerate(specs):
            self._add_slider(body, key, label, var, low, high, fmt, index)
        reset_btn = self._button(body, "恢复默认", self.reset_params, "secondary")
        reset_btn.grid(row=len(specs) * 2, column=0, sticky="ew", pady=(8, 0))

    def _add_slider(self, parent, key, label, var, low, high, fmt, index):
        top = tk.Frame(parent, bg=CARD)
        top.grid(row=index * 2, column=0, sticky="ew", pady=(4, 0))
        tk.Label(
            top,
            text=label,
            bg=CARD,
            fg=TEXT,
            font=(self.font_family, 10),
        ).pack(side="left")
        value_label = tk.Label(
            top,
            text=fmt.format(var.get()),
            bg=CARD,
            fg=ACCENT,
            font=(self.font_family, 10, "bold"),
        )
        value_label.pack(side="right")
        scale = ttk.Scale(
            parent,
            from_=low,
            to=high,
            variable=var,
            orient="horizontal",
            command=lambda _value, k=key: self._on_slider(k),
        )
        scale.grid(row=index * 2 + 1, column=0, sticky="ew")
        self._value_labels[key] = (value_label, fmt)
        var.trace_add("write", lambda *_args, k=key: self._on_slider(k))

    def _build_viewer(self, parent):
        card = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        card.grid(row=0, column=0, sticky="nsew")
        card.grid_rowconfigure(1, weight=1)
        card.grid_columnconfigure(0, weight=1)

        head = tk.Frame(card, bg=CARD)
        head.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 8))
        tk.Label(
            head,
            text="实时画面",
            bg=CARD,
            fg=TEXT,
            font=(self.font_family, 11, "bold"),
        ).pack(side="left")
        tk.Label(
            head,
            textvariable=self.source_var,
            bg=CARD,
            fg=MUTED,
            font=(self.font_family, 9),
        ).pack(side="right")

        self.image_label = tk.Label(
            card,
            bg=VIEWER_BG,
            fg="#94a3b8",
            text="加载模型后，选择图片 / 视频 / 摄像头",
            font=(self.font_family, 12),
            anchor="center",
        )
        self.image_label.grid(row=1, column=0, sticky="nsew", padx=14)
        self.image_label.bind("<Configure>", self._on_viewer_resize)

        bottom = tk.Frame(card, bg=CARD)
        bottom.grid(row=2, column=0, sticky="ew", padx=14, pady=(8, 12))
        self.result_label = tk.Label(
            bottom,
            text="姿态：无",
            bg=CARD,
            fg=MUTED,
            font=(self.font_family, 15, "bold"),
            anchor="w",
        )
        self.result_label.pack(fill="x")
        self.detail_label = tk.Label(
            bottom,
            text="",
            bg=CARD,
            fg=MUTED,
            font=(self.font_family, 9),
            anchor="w",
        )
        self.detail_label.pack(fill="x", pady=(2, 0))

    # ------------------------------------------------------------ 参数 / 控件
    def _sync_settings(self):
        values = {key: var.get() for key, var in self._vars.items()}
        with self._settings_lock:
            self._settings.update(values)

    def _snapshot_settings(self):
        with self._settings_lock:
            return dict(self._settings)

    def _on_slider(self, key):
        var = self._vars[key]
        label, fmt = self._value_labels[key]
        try:
            label.config(text=fmt.format(var.get()))
        except tk.TclError:
            pass
        self._sync_settings()

    def reset_params(self):
        defaults = {"conf": 0.25, "iou": 0.70, "tilt": 0.10, "torso": 20.0, "neck": 40.0}
        for key, value in defaults.items():
            self._vars[key].set(value)
        self._sync_settings()

    def _refresh_controls(self):
        model_ready = self.pose_estimator is not None
        idle = not self.video_running and not self._busy
        source_state = "normal" if (model_ready and idle) else "disabled"
        for button in (self.btn_image, self.btn_video, self.btn_camera):
            button.config(state=source_state)
        snapshot_ready = model_ready and (self.video_running or self._last_frame is not None)
        self.btn_snapshot.config(state="normal" if snapshot_ready else "disabled")
        self.btn_stop.config(state="normal" if self.video_running else "disabled")
        self.load_btn.config(
            state="disabled" if (self._loading or self.video_running or self._busy) else "normal"
        )
        self.device_combo.config(
            state="disabled" if (self._loading or self.video_running or self._busy) else "readonly"
        )

    def _set_source_text(self, text):
        self.source_var.set(text)
        self.source_label.config(text="当前：" + text)

    # ------------------------------------------------------------ 模型加载
    def load_model(self):
        if self._loading:
            return
        if self.video_running or self._busy:
            messagebox.showinfo("提示", "请先停止当前播放/处理，再加载模型。")
            return
        self._loading = True
        self.load_btn.config(text="加载中…")
        self.model_status.config(text="● 正在加载模型…", fg=WARNING)
        self.status_var.set("正在加载模型，请稍候…")
        self._refresh_controls()
        choice = self.device_var.get()
        threading.Thread(target=self._load_model_worker, args=(choice,), daemon=True).start()

    def _load_model_worker(self, choice):
        candidates = []
        if choice == "CPU":
            candidates = [("cpu", "CPU")]
        elif choice == "GPU":
            candidates = [(0, "GPU"), ("cpu", "CPU")]
        else:
            device = resolve_device("自动")
            candidates.append((device, device_label(device)))
            if device != "cpu":
                candidates.append(("cpu", "CPU"))
        last_error = None
        for device, label in candidates:
            try:
                estimator = YOLOv8Pose(self.model_path, device=device)
                self._ui(self._on_model_loaded, estimator, label)
                return
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        self._ui(self._on_model_error, str(last_error))

    def _on_model_loaded(self, estimator, label):
        self.pose_estimator = estimator
        self._loading = False
        self.load_btn.config(text="重新加载模型")
        self.model_status.config(text="● 模型已加载 · " + label, fg=SUCCESS)
        self.status_var.set("模型已加载，选择输入源开始检测")
        self._refresh_controls()

    def _on_model_error(self, message):
        self._loading = False
        if self.pose_estimator is None:
            self.load_btn.config(text="加载模型")
            self.model_status.config(text="● 模型加载失败", fg=DANGER)
            self.status_var.set("模型加载失败")
        else:
            self.load_btn.config(text="重新加载模型")
            self.model_status.config(text="● 加载失败，继续使用旧模型", fg=WARNING)
            self.status_var.set("模型加载失败，继续使用旧模型")
        self._refresh_controls()
        messagebox.showerror("模型加载失败", message)

    # ------------------------------------------------------------ 输入源
    def _ensure_ready(self):
        if self.pose_estimator is None:
            messagebox.showwarning("提示", "请先加载模型。")
            return False
        if self.video_running or self._busy:
            messagebox.showinfo("提示", "请先停止当前播放/处理。")
            return False
        return True

    def open_image(self):
        if not self._ensure_ready():
            return
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        self._set_source_text("图片：" + Path(path).name)
        self._busy = True
        self.status_var.set("正在处理图片…")
        self._refresh_controls()
        threading.Thread(target=self._image_worker, args=(path,), daemon=True).start()

    def _image_worker(self, path):
        frame = read_image_bgr(path)
        if frame is None:
            self._ui(self._on_worker_error, "无法读取图片文件。")
            return
        estimator = self.pose_estimator
        settings = self._snapshot_settings()
        started = time.time()
        try:
            annotated, count, analyses = estimator.process_frame(
                frame,
                settings["conf"],
                settings["iou"],
                settings["tilt"],
                settings["torso"],
                settings["neck"],
            )
        except Exception as exc:  # noqa: BLE001
            self._ui(self._on_worker_error, "处理图片失败：%s" % exc)
            return
        elapsed_ms = (time.time() - started) * 1000.0
        self._ui(self._on_image_processed, annotated, count, analyses, elapsed_ms)

    def _on_image_processed(self, frame, count, analyses, elapsed_ms):
        self._busy = False
        with self._last_frame_lock:
            self._last_frame = frame.copy()
        self._render_current()
        self._update_result(count, analyses)
        self.fps_var.set("推理 %.0f ms" % elapsed_ms)
        self.status_var.set("图片处理完成")
        self._refresh_controls()

    def open_video(self):
        if not self._ensure_ready():
            return
        path = filedialog.askopenfilename(
            title="选择视频",
            filetypes=[
                ("视频文件", "*.mp4 *.avi *.mov *.mkv *.webm"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            messagebox.showerror("错误", "无法打开视频文件：\n%s" % path)
            return
        self._start_capture(cap, "视频：" + Path(path).name, is_video=True)

    def open_camera(self):
        if not self._ensure_ready():
            return
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("错误", "无法打开摄像头，请检查系统权限或设备占用。")
            return
        self._start_capture(cap, "摄像头", is_video=False)

    def _start_capture(self, cap, source, is_video):
        self.cap = cap
        self._stop_event.clear()
        self.video_running = True
        self._fps = 0.0
        self._set_source_text(source)
        self.status_var.set("正在运行：" + source)
        self.fps_var.set("FPS --")
        self._refresh_controls()
        self.video_thread = threading.Thread(
            target=self._capture_loop,
            args=(cap, source, is_video),
            daemon=True,
        )
        self.video_thread.start()

    def _capture_loop(self, cap, source, is_video):
        estimator = self.pose_estimator
        source_fps = 30.0
        if is_video:
            reported = cap.get(cv2.CAP_PROP_FPS)
            if reported and 1.0 <= reported <= 120.0:
                source_fps = float(reported)
        frame_delay = 1.0 / source_fps if is_video else 0.0
        fps_started = time.time()
        fps_frames = 0
        failed = False

        while not self._stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            settings = self._snapshot_settings()
            started = time.time()
            try:
                annotated, count, analyses = estimator.process_frame(
                    frame,
                    settings["conf"],
                    settings["iou"],
                    settings["tilt"],
                    settings["torso"],
                    settings["neck"],
                )
            except Exception as exc:  # noqa: BLE001
                failed = True
                self._ui(self._on_worker_error, "处理画面失败：%s" % exc)
                break
            elapsed_ms = (time.time() - started) * 1000.0

            with self._last_frame_lock:
                self._last_frame = annotated.copy()

            fps_frames += 1
            now = time.time()
            if now - fps_started >= 0.5:
                self._fps = fps_frames / (now - fps_started)
                fps_frames = 0
                fps_started = now

            with self._pending_frame_lock:
                self._pending_frame = (
                    annotated,
                    count,
                    analyses,
                    self._fps,
                    elapsed_ms,
                    source,
                )

            if frame_delay:
                consumed = time.time() - started
                time.sleep(max(0.0, frame_delay - consumed))
            else:
                time.sleep(0.005)

        try:
            cap.release()
        except Exception:
            pass
        natural_end = (not failed) and (not self._stop_event.is_set())
        self._ui(self._on_capture_finished, source, natural_end)

    def _on_frame(self, frame, count, analyses, fps, elapsed_ms, source):
        with self._last_frame_lock:
            self._last_frame = frame
        self._render_current()
        self._update_result(count, analyses)
        self.fps_var.set("FPS %.1f · 推理 %.0f ms" % (fps, elapsed_ms))
        self.status_var.set("正在运行：" + source)

    def _on_capture_finished(self, source, natural_end):
        self.video_running = False
        self.cap = None
        self.video_thread = None
        self.status_var.set("视频播放结束" if natural_end else "已停止：" + source)
        self.fps_var.set("FPS --")
        self._refresh_controls()

    def stop_capture(self):
        if not self.video_running:
            return
        self._stop_event.set()
        self.btn_stop.config(state="disabled")
        self.status_var.set("正在停止…")

    # ------------------------------------------------------------ 结果 / 显示
    def _update_result(self, count, analyses):
        if count == 0:
            self.result_label.config(text="未检测到人", fg=MUTED)
            self.detail_label.config(text="")
            return
        labels = [analysis.label for analysis in analyses]
        counts = Counter(labels)
        summary = " · ".join(
            ("%s ×%d" % (label, amount)) if amount > 1 else label
            for label, amount in counts.items()
        )
        color = SUCCESS
        if any(label in ("左侧斜", "右侧斜") for label in labels):
            color = DANGER
        elif any(label in ("低头", "驼背") for label in labels):
            color = WARNING
        elif any(label in ("未知", "坐姿(关键点不足)") for label in labels):
            color = MUTED
        self.result_label.config(text="检测到 %d 人 · %s" % (count, summary), fg=color)
        if count == 1:
            detail = format_metrics(analyses[0])
        else:
            detail = "多人检测：角度指标取第一人" if analyses[0].neck_angle is not None else ""
        self.detail_label.config(text=detail)

    def _render_current(self):
        self._resize_after_id = None
        with self._last_frame_lock:
            frame = self._last_frame
        if frame is None:
            try:
                self.image_label.configure(image="", text="加载模型后，选择图片 / 视频 / 摄像头")
                self.image_label.image = None
            except tk.TclError:
                pass
            return
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            available_w = self.image_label.winfo_width() - 4
            available_h = self.image_label.winfo_height() - 4
            if available_w <= 20 or available_h <= 20:
                available_w, available_h = 760, 480
            image_w, image_h = image.size
            scale = min(available_w / float(image_w), available_h / float(image_h))
            if scale <= 0:
                scale = 1.0
            new_w = max(1, int(image_w * scale))
            new_h = max(1, int(image_h * scale))
            if (new_w, new_h) != (image_w, image_h):
                image = image.resize((new_w, new_h), RESAMPLE)
            photo = ImageTk.PhotoImage(image)
            self.image_label.configure(image=photo, text="")
            self.image_label.image = photo
        except Exception:
            pass

    def _on_viewer_resize(self, _event=None):
        if self._resize_after_id is not None:
            try:
                self.root.after_cancel(self._resize_after_id)
            except tk.TclError:
                pass
        self._resize_after_id = self.root.after(120, self._render_current)

    def save_snapshot(self):
        with self._last_frame_lock:
            frame = None if self._last_frame is None else self._last_frame.copy()
        if frame is None:
            messagebox.showinfo("提示", "当前没有可保存的画面。")
            return
        default_name = "snapshot_%s.png" % time.strftime("%Y%m%d_%H%M%S")
        path = filedialog.asksaveasfilename(
            title="保存截图",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG 图片", "*.png"), ("JPEG 图片", "*.jpg")],
        )
        if not path:
            return
        extension = Path(path).suffix.lower()
        if extension not in (".png", ".jpg", ".jpeg"):
            path += ".png"
            extension = ".png"
        if extension == ".jpeg":
            extension = ".jpg"
        ok, buffer = cv2.imencode(extension, frame)
        if not ok:
            messagebox.showerror("错误", "截图编码失败。")
            return
        try:
            buffer.tofile(path)
        except OSError as exc:
            messagebox.showerror("错误", "保存截图失败：\n%s" % exc)
            return
        self.status_var.set("截图已保存：" + path)

    # ------------------------------------------------------------ 线程通信 / 退出
    def _ui(self, func, *args):
        self._ui_queue.put((func, args))

    def _poll_ui(self):
        try:
            while True:
                func, args = self._ui_queue.get_nowait()
                try:
                    func(*args)
                except Exception:
                    pass
        except queue.Empty:
            pass
        with self._pending_frame_lock:
            pending = self._pending_frame
            self._pending_frame = None
        if pending is not None:
            try:
                self._on_frame(*pending)
            except Exception:
                pass
        try:
            self._poll_id = self.root.after(30, self._poll_ui)
        except tk.TclError:
            pass

    def _on_worker_error(self, message):
        self._busy = False
        self.status_var.set("处理失败")
        self._refresh_controls()
        messagebox.showerror("错误", message)

    def on_close(self):
        self._stop_event.set()
        cap = self.cap
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if self._poll_id is not None:
            try:
                self.root.after_cancel(self._poll_id)
            except tk.TclError:
                pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def enable_high_dpi():
    """Windows 高分屏下避免界面模糊；其他平台无副作用。"""
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def main():
    enable_high_dpi()
    root = tk.Tk()
    PoseGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
