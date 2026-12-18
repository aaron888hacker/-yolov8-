"""YOLOv8-Pose 实时姿态 / 坐姿检测 GUI.

运行方式（在仓库根目录）：
    python src/main.py

界面：深色仪表盘风格
- 顶栏品牌区 + 模型状态胶囊
- 侧栏卡片：模型 / 输入源 / 参数（自定义圆角按钮、分段选择器、滑条）
- 主区域：指标卡片（人数 / 姿态 / FPS / 推理耗时）+ 画面卡片 + 姿态指标条
- 线程通信全部走队列 / 只保留最新帧的槽位，工作线程不直接访问 Tk
- 支持图片、视频文件、摄像头三种输入，支持保存截图（Ctrl+S）
"""
from __future__ import annotations

import functools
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
from tkinter import filedialog, messagebox
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk

ROOT = Path(__file__).resolve().parent.parent
APP_TITLE = "YOLOv8-Pose 坐姿识别"
APP_VERSION = "1.3.0"
DEFAULT_MODEL = ROOT / "yolov8n-pose.pt"

try:  # python src/main.py
    from .pose_logic import analyze_pose, format_metrics
except ImportError:  # python src/main.py / 直接导入
    from pose_logic import analyze_pose, format_metrics

# ---------------------------------------------------------------- 主题配色
BG = "#0b1220"
HEADER_BG = "#0c1526"
FOOTER_BG = "#080f1c"
PANEL = "#111b2e"
PANEL_ALT = "#0c1628"
BORDER = "#22304a"
BORDER_HI = "#32486b"
TEXT = "#e8eefc"
MUTED = "#9aa9c2"
DIM = "#6b7d99"
ACCENT = "#38bdf8"
ACCENT_HI = "#7dd3fc"
ACCENT_SOFT = "#17324a"
SUCCESS = "#4ade80"
SUCCESS_SOFT = "#10352a"
WARNING = "#fbbf24"
DANGER = "#f87171"
VIEWER_BG = "#070d19"
TRACK = "#1c2a42"

# 兼容旧命名
CARD = PANEL
HEADER_MUTED = MUTED

SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (12, 14), (13, 15), (14, 16),
]

LABEL_RGB = {
    "正常坐姿": (22, 163, 74),
    "坐姿": (22, 163, 74),
    "坐姿 (腿伸直)": (22, 163, 74),
    "坐姿 (低角度)": (22, 163, 74),
    "站立": (56, 189, 248),
    "微屈/倚靠": (217, 119, 6),
    "深蹲": (217, 119, 6),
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


def _hex_to_rgb(color: str) -> Tuple[int, int, int]:
    color = color.lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


@functools.lru_cache(maxsize=1)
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


# ---------------------------------------------------------------- 自绘控件工具
def _round_rect_fill(canvas, x1, y1, x2, y2, radius, color, tags=""):
    """在 Canvas 上画一个填充圆角矩形（矩形 + 4 个圆角）。"""
    if x2 - x1 < 1 or y2 - y1 < 1:
        return
    r = max(0.0, min(float(radius), (x2 - x1) / 2.0, (y2 - y1) / 2.0))
    if r <= 0.5:
        canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline=color, width=0, tags=tags)
        return
    canvas.create_rectangle(x1 + r, y1, x2 - r, y2, fill=color, outline=color, width=0, tags=tags)
    canvas.create_rectangle(x1, y1 + r, x2, y2 - r, fill=color, outline=color, width=0, tags=tags)
    d = 2 * r
    canvas.create_oval(x1, y1, x1 + d, y1 + d, fill=color, outline=color, width=0, tags=tags)
    canvas.create_oval(x2 - d, y1, x2, y1 + d, fill=color, outline=color, width=0, tags=tags)
    canvas.create_oval(x1, y2 - d, x1 + d, y2, fill=color, outline=color, width=0, tags=tags)
    canvas.create_oval(x2 - d, y2 - d, x2, y2, fill=color, outline=color, width=0, tags=tags)


def rounded_rect(canvas, x1, y1, x2, y2, radius, fill, outline=None, width=1, tags=""):
    """填充圆角矩形，可选描边（描边通过内外两层实现）。"""
    if outline and width > 0:
        _round_rect_fill(canvas, x1, y1, x2, y2, radius, outline, tags=tags)
        inset = float(width)
        _round_rect_fill(
            canvas,
            x1 + inset,
            y1 + inset,
            x2 - inset,
            y2 - inset,
            max(0.0, radius - inset),
            fill,
            tags=tags,
        )
    else:
        _round_rect_fill(canvas, x1, y1, x2, y2, radius, fill, tags=tags)


class Card(tk.Canvas):
    """圆角卡片容器：内部 body 是普通 Frame，可直接放置其他控件。"""

    def __init__(self, parent, padding=14, radius=14, fill=PANEL, outline=BORDER, expand=False):
        super().__init__(
            parent,
            bg=parent.cget("bg"),
            highlightthickness=0,
            bd=0,
        )
        self._padding = padding
        self._radius = radius
        self._fill = fill
        self._outline = outline
        self._expand = expand
        self._cur_height = 0
        self.body = tk.Frame(self, bg=fill)
        self._win = self.create_window(padding, padding, anchor="nw", window=self.body)
        self.bind("<Configure>", self._on_canvas_configure)
        self.body.bind("<Configure>", self._on_body_configure)

    def _on_body_configure(self, _event=None):
        if not self._expand:
            wanted = self.body.winfo_reqheight() + 2 * self._padding
            if wanted > 1 and wanted != self._cur_height:
                self._cur_height = wanted
                super().configure(height=wanted)
        self._redraw()

    def _on_canvas_configure(self, event):
        inner_w = max(1, event.width - 2 * self._padding)
        self.itemconfigure(self._win, width=inner_w)
        if self._expand:
            self.itemconfigure(self._win, height=max(1, event.height - 2 * self._padding))
        self._redraw()

    def _redraw(self):
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 1 or height <= 1:
            return
        self.delete("card_bg")
        rounded_rect(
            self,
            1,
            1,
            width - 1,
            height - 1,
            self._radius,
            fill=self._fill,
            outline=self._outline,
            width=1,
            tags="card_bg",
        )
        self.tag_lower("card_bg")


class RoundedButton(tk.Canvas):
    """自绘圆角按钮，跨平台外观一致，支持悬停 / 按下 / 禁用状态。"""

    PALETTES = {
        "primary": {
            "fill": "#22d3ee", "hover": "#67e8f9", "press": "#06b6d4",
            "fg": "#04121a", "outline": "#22d3ee", "hover_outline": "#a5f3fc",
            "disabled_fill": "#1b283f", "disabled_fg": "#5b6e8c", "disabled_outline": "#243450",
        },
        "secondary": {
            "fill": "#1a2942", "hover": "#243755", "press": "#152238",
            "fg": TEXT, "outline": "#2b3d5c", "hover_outline": "#45608a",
            "disabled_fill": "#151f33", "disabled_fg": "#5b6e8c", "disabled_outline": "#22304a",
        },
        "success": {
            "fill": "#10352a", "hover": "#17493b", "press": "#0c2a22",
            "fg": SUCCESS, "outline": "#1f5a45", "hover_outline": "#2f7d60",
            "disabled_fill": "#141f2f", "disabled_fg": "#5b6e8c", "disabled_outline": "#22304a",
        },
        "danger": {
            "fill": "#36151f", "hover": "#4a1e2b", "press": "#2a1018",
            "fg": "#fca5a5", "outline": "#5c2433", "hover_outline": "#7a3144",
            "disabled_fill": "#151f33", "disabled_fg": "#5b6e8c", "disabled_outline": "#22304a",
        },
    }

    def __init__(self, parent, text="", command=None, kind="secondary", height=34, font=None):
        super().__init__(
            parent,
            bg=parent.cget("bg"),
            height=height,
            width=20,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self._text = text
        self._command = command
        self._kind = kind
        self._font = font
        self._state = "normal"
        self._hover = False
        self._pressed = False
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)

    # 兼容 tk.Button 的 config / configure 接口
    def config(self, **kwargs):
        redraw = False
        if "state" in kwargs:
            state = kwargs.pop("state")
            if state in ("normal", "disabled"):
                self._state = state
                redraw = True
        if "text" in kwargs:
            self._text = kwargs.pop("text")
            redraw = True
        if "command" in kwargs:
            self._command = kwargs.pop("command")
        if kwargs:
            super().config(**kwargs)
        if redraw:
            self._on_leave()
            self._redraw()
        return None

    configure = config

    def set_command(self, command):
        self._command = command

    def _on_enter(self, _event=None):
        self._hover = True
        if self._state == "normal":
            self.configure(cursor="hand2")
        self._redraw()

    def _on_leave(self, _event=None):
        self._hover = False
        self._pressed = False
        self._redraw()

    def _on_press(self, _event=None):
        if self._state != "normal":
            return
        self._pressed = True
        self._redraw()

    def _on_release(self, event=None):
        if self._state != "normal":
            return
        was_pressed = self._pressed
        self._pressed = False
        self._redraw()
        if was_pressed and self._command is not None:
            if event is not None:
                w = max(1, self.winfo_width())
                h = max(1, self.winfo_height())
                if not (0 <= event.x <= w and 0 <= event.y <= h):
                    return
            self._command()

    def _redraw(self):
        self.delete("all")
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 1 or height <= 1:
            return
        palette = self.PALETTES.get(self._kind, self.PALETTES["secondary"])
        if self._state == "disabled":
            fill = palette["disabled_fill"]
            outline = palette["disabled_outline"]
            fg = palette["disabled_fg"]
        else:
            if self._pressed:
                fill = palette["press"]
                outline = palette["hover_outline"]
            elif self._hover:
                fill = palette["hover"]
                outline = palette["hover_outline"]
            else:
                fill = palette["fill"]
                outline = palette["outline"]
            fg = palette["fg"]
        rounded_rect(self, 1, 1, width - 1, height - 1, 8, fill=fill, outline=outline, width=1)
        font = self._font or (self._ui_family(), 10, "bold")
        self.create_text(width / 2.0, height / 2.0, text=self._text, fill=fg, font=font)

    def _ui_family(self):
        return _pick_ui_font()


class ModernSlider(tk.Canvas):
    """自绘圆角滑条：彩色进度条 + 圆形滑块，支持拖动与方向键。"""

    def __init__(self, parent, variable, from_, to, command=None, accent=ACCENT):
        super().__init__(
            parent,
            bg=parent.cget("bg"),
            height=25,
            width=20,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
            takefocus=1,
        )
        self.variable = variable
        self.low = float(from_)
        self.high = float(to)
        self.command = command
        self.accent = accent
        self._hover = False
        self._drag = False
        self._trace = variable.trace_add("write", self._on_var_write)
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Button-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Left>", lambda _e: self._nudge(-1))
        self.bind("<Right>", lambda _e: self._nudge(1))
        self.bind("<Destroy>", self._on_destroy, add="+")

    def _on_var_write(self, *_args):
        if self.winfo_exists():
            self._redraw()

    def _on_destroy(self, _event=None):
        try:
            self.variable.trace_remove("write", self._trace)
        except Exception:
            pass

    def _value(self):
        try:
            return float(self.variable.get())
        except (tk.TclError, ValueError):
            return self.low

    def _fraction(self):
        span = self.high - self.low
        if span <= 0:
            return 0.0
        return max(0.0, min(1.0, (self._value() - self.low) / span))

    def _bounds(self):
        width = max(1, self.winfo_width())
        return 10.0, max(11.0, width - 10.0)

    def _set_from_event(self, event):
        x1, x2 = self._bounds()
        fraction = max(0.0, min(1.0, (event.x - x1) / max(1.0, x2 - x1)))
        value = self.low + fraction * (self.high - self.low)
        self.variable.set(value)
        if self.command is not None:
            try:
                self.command(value)
            except TypeError:
                self.command()

    def _on_press(self, event):
        self.focus_set()
        self._drag = True
        self._set_from_event(event)
        self._redraw()

    def _on_drag(self, event):
        if self._drag:
            self._set_from_event(event)
            self._redraw()

    def _on_release(self, _event=None):
        self._drag = False
        self._redraw()

    def _on_enter(self, _event=None):
        self._hover = True
        self._redraw()

    def _on_leave(self, _event=None):
        self._hover = False
        self._redraw()

    def _nudge(self, direction):
        step = (self.high - self.low) / 100.0
        value = max(self.low, min(self.high, self._value() + direction * step))
        self.variable.set(value)
        if self.command is not None:
            try:
                self.command(value)
            except TypeError:
                self.command()
        return "break"

    def _redraw(self):
        self.delete("all")
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 2 or height <= 2:
            return
        x1, x2 = self._bounds()
        cy = height / 2.0
        x = x1 + (x2 - x1) * self._fraction()
        rounded_rect(self, x1, cy - 3, x2, cy + 3, 3, fill=TRACK)
        if x - x1 > 1:
            rounded_rect(self, x1, cy - 3, max(x1 + 2, x), cy + 3, 3, fill=self.accent)
        r = 8.0 if (self._hover or self._drag) else 7.0
        fill = self.accent if self._drag else "#f8fafc"
        outline = "#ffffff" if self._drag else self.accent
        self.create_oval(x - r, cy - r, x + r, cy + r, fill=fill, outline=outline, width=2)


class SegmentedControl(tk.Canvas):
    """分段选择器（替代下拉框），外观更统一。"""

    def __init__(self, parent, variable, options, command=None, width=156, height=32):
        super().__init__(
            parent,
            bg=parent.cget("bg"),
            width=width,
            height=height,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.variable = variable
        self.options = list(options)
        self.command = command
        self._state = "normal"
        self._hover_index = -1
        self._trace = variable.trace_add("write", self._on_var_write)
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Button-1>", self._on_click)
        self.bind("<Motion>", self._on_motion)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Destroy>", self._on_destroy, add="+")

    def _on_var_write(self, *_args):
        if self.winfo_exists():
            self._redraw()

    def _on_destroy(self, _event=None):
        try:
            self.variable.trace_remove("write", self._trace)
        except Exception:
            pass

    def config(self, **kwargs):
        if "state" in kwargs:
            state = kwargs.pop("state")
            if state in ("normal", "disabled", "readonly"):
                self._state = "disabled" if state == "disabled" else "normal"
                self.configure(cursor="hand2" if self._state == "normal" else "")
                self._redraw()
        if kwargs:
            super().config(**kwargs)
        return None

    configure = config

    def _index_from_x(self, x):
        width = max(1, self.winfo_width())
        seg = (width - 6.0) / max(1, len(self.options))
        index = int((x - 3.0) / seg)
        return max(0, min(len(self.options) - 1, index))

    def _on_motion(self, event):
        if self._state != "normal":
            return
        idx = self._index_from_x(event.x)
        if idx != self._hover_index:
            self._hover_index = idx
            self._redraw()

    def _on_leave(self, _event=None):
        if self._hover_index != -1:
            self._hover_index = -1
            self._redraw()

    def _on_click(self, event):
        if self._state != "normal":
            return
        index = self._index_from_x(event.x)
        self.variable.set(self.options[index])
        if self.command is not None:
            self.command(self.options[index])

    def _redraw(self):
        self.delete("all")
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 2 or height <= 2:
            return
        rounded_rect(self, 1, 1, width - 1, height - 1, 9, fill=PANEL_ALT, outline=BORDER, width=1)
        n = max(1, len(self.options))
        seg = (width - 6.0) / n
        current = self.variable.get()
        family = _pick_ui_font()
        for index, option in enumerate(self.options):
            x1 = 3.0 + index * seg
            x2 = x1 + seg
            active = option == current
            if active:
                fill = ACCENT if self._state == "normal" else "#25364f"
                rounded_rect(
                    self,
                    x1 + 2,
                    4,
                    x2 - 2,
                    height - 4,
                    7,
                    fill=fill,
                )
                fg = "#04121a" if self._state == "normal" else DIM
                font = (family, 9, "bold")
            else:
                if self._state == "normal" and index == self._hover_index:
                    rounded_rect(self, x1 + 2, 4, x2 - 2, height - 4, 7, fill="#16243c")
                fg = MUTED if self._state == "normal" else DIM
                font = (family, 9)
            self.create_text(
                (x1 + x2) / 2.0,
                height / 2.0,
                text=option,
                fill=fg,
                font=font,
            )


class Pill(tk.Canvas):
    """圆角小标签，可带状态圆点。"""

    def __init__(self, parent, text="", fg=MUTED, fill=PANEL_ALT, outline=BORDER,
                 dot=None, font=None, height=24, padx=10, bg=None):
        super().__init__(
            parent,
            bg=bg or parent.cget("bg"),
            height=height,
            width=10,
            highlightthickness=0,
            bd=0,
        )
        self._font = font or (_pick_ui_font(), 9)
        self._height = height
        self._cur_width = 0
        self._padx = padx
        self._fg = fg
        self._fill = fill
        self._outline = outline
        self._dot = dot
        self._text = text
        self.bind("<Configure>", lambda _e: self._redraw())
        self.set(text, fg=fg, fill=fill, outline=outline, dot=dot)

    def set(self, text, fg=None, fill=None, outline=None, dot=None):
        self._text = text
        if fg is not None:
            self._fg = fg
        if fill is not None:
            self._fill = fill
        if outline is not None:
            self._outline = outline
        if dot is not None:
            self._dot = dot
        self._resize()
        self._redraw()

    def _resize(self):
        font = tkfont.Font(root=self, font=self._font)
        text_w = font.measure(self._text)
        extra = 12 if self._dot else 0
        width = int(text_w + 2 * self._padx + extra)
        if width != self._cur_width:
            self._cur_width = width
            super().configure(width=width)

    def _redraw(self):
        self.delete("all")
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 2 or height <= 2:
            return
        rounded_rect(self, 1, 1, width - 1, height - 1, height / 2.0, fill=self._fill,
                     outline=self._outline, width=1)
        text_x = width / 2.0
        if self._dot:
            r = 3.2
            cx = self._padx + r
            cy = height / 2.0
            self.create_oval(cx - r, cy - r, cx + r, cy + r, fill=self._dot, outline=self._dot)
            text_x = (cx + r + self._padx + (width - self._padx)) / 2.0 + 0.5
        self.create_text(text_x, height / 2.0, text=self._text, fill=self._fg, font=self._font)


class StatTile(tk.Canvas):
    """顶部指标卡片：小标题 + 大数值。"""

    def __init__(self, parent, caption, accent=ACCENT, height=76):
        super().__init__(
            parent,
            bg=parent.cget("bg"),
            height=height,
            width=20,
            highlightthickness=0,
            bd=0,
        )
        self._caption = caption
        self._accent = accent
        self._value = "—"
        self._value_color = TEXT
        self._font_cache: Dict[int, tkfont.Font] = {}
        self.bind("<Configure>", lambda _e: self._redraw())

    def set(self, value, color=None):
        self._value = str(value)
        if color is not None:
            self._value_color = color
        if self.winfo_exists():
            self._redraw()

    def _fit_value(self, max_width):
        family = _pick_ui_font()
        for size in range(17, 9, -1):
            font = self._font_cache.get(size)
            if font is None:
                font = tkfont.Font(root=self, family=family, size=size, weight="bold")
                self._font_cache[size] = font
            if font.measure(self._value) <= max_width:
                return self._value, (family, size, "bold")
        font = self._font_cache[10]
        text = self._value
        while len(text) > 1 and font.measure(text + "…") > max_width:
            text = text[:-1]
        return text + "…", (family, 10, "bold")

    def _redraw(self):
        self.delete("all")
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 2 or height <= 2:
            return
        rounded_rect(self, 1, 1, width - 1, height - 1, 13, fill=PANEL, outline=BORDER, width=1)
        # 左侧强调竖条
        rounded_rect(self, 13, 15, 17, 30, 2, fill=self._accent)
        family = _pick_ui_font()
        self.create_text(25, 22, text=self._caption, fill=MUTED, font=(family, 9), anchor="w")
        value, value_font = self._fit_value(max(20, width - 28))
        self.create_text(15, 37, text=value, fill=self._value_color,
                         font=value_font, anchor="nw")


class MeterBar(tk.Canvas):
    """细圆角进度条，用于显示角度相对阈值的占比。"""

    def __init__(self, parent, height=6):
        super().__init__(
            parent,
            bg=parent.cget("bg"),
            height=height,
            width=20,
            highlightthickness=0,
            bd=0,
        )
        self._fraction = 0.0
        self._color = ACCENT
        self.bind("<Configure>", lambda _e: self._redraw())

    def set(self, fraction, color):
        self._fraction = max(0.0, min(1.0, float(fraction)))
        self._color = color
        if self.winfo_exists():
            self._redraw()

    def _redraw(self):
        self.delete("all")
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 2 or height <= 2:
            return
        r = height / 2.0
        rounded_rect(self, 0, 0, width, height, r, fill=TRACK)
        if self._fraction > 0:
            fill_w = max(height, width * self._fraction)
            rounded_rect(self, 0, 0, min(width, fill_w), height, r, fill=self._color)


class MetricChip(tk.Frame):
    """画面底部的姿态指标块：名称 / 数值 / 阈值进度条。"""

    def __init__(self, parent, title):
        super().__init__(parent, bg=PANEL)
        family = _pick_ui_font()
        self.title_label = tk.Label(
            self, text=title, bg=PANEL, fg=MUTED, font=(family, 9), anchor="w"
        )
        self.title_label.pack(fill="x")
        self.value_label = tk.Label(
            self, text="—", bg=PANEL, fg=TEXT, font=(family, 12, "bold"), anchor="w"
        )
        self.value_label.pack(fill="x", pady=(1, 4))
        self.bar = MeterBar(self, height=6)
        self.bar.pack(fill="x")

    def update_chip(self, title, value, fraction, color):
        self.title_label.config(text=title)
        self.value_label.config(text=value)
        self.bar.set(fraction, color)


# ---------------------------------------------------------------- 模型封装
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
        base = Image.fromarray(rgb).convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        font_size = max(16, min(34, int(min(width, height) / 32)))
        font = self._font(font_size)
        line_width = max(2, int(round(min(width, height) / 360.0)))
        box_radius = max(6, font_size // 2)

        for index, analysis in enumerate(analyses):
            x1, y1, x2, y2 = [int(round(value)) for value in boxes[index]]
            x1 = max(0, min(width - 1, x1))
            y1 = max(0, min(height - 1, y1))
            x2 = max(0, min(width - 1, x2))
            y2 = max(0, min(height - 1, y2))
            color = LABEL_RGB.get(analysis.label, DEFAULT_LABEL_RGB)

            if x2 - x1 > 4 and y2 - y1 > 4:
                draw.rounded_rectangle(
                    (x1, y1, x2, y2),
                    radius=box_radius,
                    fill=color + (26,),
                    outline=color + (255,),
                    width=max(2, line_width + 1),
                )

            person = keypoints[index]
            for start, end in SKELETON:
                if _kp_conf(person[start]) >= 0.5 and _kp_conf(person[end]) >= 0.5:
                    p1 = (float(person[start][0]), float(person[start][1]))
                    p2 = (float(person[end][0]), float(person[end][1]))
                    draw.line((p1, p2), fill=(7, 13, 25, 190), width=line_width + 3)
                    draw.line((p1, p2), fill=(56, 189, 248, 255), width=line_width + 1)
            point_r = max(3, int(round(font_size * 0.17)))
            for keypoint in person:
                if _kp_conf(keypoint) >= 0.5:
                    x, y = float(keypoint[0]), float(keypoint[1])
                    draw.ellipse(
                        (x - point_r - 1, y - point_r - 1, x + point_r + 1, y + point_r + 1),
                        fill=(7, 13, 25, 220),
                    )
                    draw.ellipse(
                        (x - point_r, y - point_r, x + point_r, y + point_r),
                        fill=(74, 222, 128, 255),
                    )

            text = analysis.label
            text_box = draw.textbbox((0, 0), text, font=font)
            text_width = text_box[2] - text_box[0]
            text_height = text_box[3] - text_box[1]
            pad_x = max(8, font_size // 3)
            pad_y = max(4, font_size // 5)
            chip_w = text_width + 2 * pad_x
            chip_h = text_height + 2 * pad_y
            label_x = max(0, min(x1, width - chip_w - 4))
            label_y = y1 - chip_h - 6
            if label_y < 0:
                label_y = y1 + 4
            label_y = max(0, min(label_y, height - chip_h))
            draw.rounded_rectangle(
                (label_x, label_y, label_x + chip_w, label_y + chip_h),
                radius=max(4, chip_h // 4),
                fill=color + (245,),
            )
            draw.text(
                (label_x + pad_x, label_y + pad_y - text_box[1]),
                text,
                font=font,
                fill=(255, 255, 255, 255),
            )

        composed = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- 主界面
class PoseGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1280x860")
        self.root.minsize(1060, 780)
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

        self._build_ui()
        self._sync_settings()
        self._refresh_controls()
        self._render_current()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.bind("<Escape>", lambda _event: self.stop_capture())
        self.root.bind("<Control-s>", self._on_save_shortcut)
        try:
            self.root.bind("<Command-s>", self._on_save_shortcut)
        except tk.TclError:
            pass
        self._poll_id = self.root.after(30, self._poll_ui)

    def _on_save_shortcut(self, _event=None):
        self.save_snapshot()
        return "break"

    # ------------------------------------------------------------ 界面搭建
    def _build_ui(self):
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self._build_header()

        main = tk.Frame(self.root, bg=BG)
        main.grid(row=1, column=0, sticky="nsew", padx=16, pady=(14, 10))
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=0)
        main.grid_columnconfigure(1, weight=1)
        self._main = main

        # 侧栏：外层 Canvas 支持窄窗口下滚动，默认高度足够时不显示滚动条。
        sidebar_wrap = tk.Frame(main, bg=BG, width=384)
        sidebar_wrap.grid(row=0, column=0, sticky="ns", padx=(0, 8))
        sidebar_wrap.grid_propagate(False)
        sidebar_wrap.grid_rowconfigure(0, weight=1)
        sidebar_wrap.grid_columnconfigure(0, weight=1)
        self._sidebar_wrap = sidebar_wrap

        self._sidebar_canvas = tk.Canvas(
            sidebar_wrap, bg=BG, highlightthickness=0, bd=0, width=370
        )
        self._sidebar_canvas.grid(row=0, column=0, sticky="ns")
        self._sidebar_scroll = tk.Scrollbar(
            sidebar_wrap,
            orient="vertical",
            command=self._sidebar_canvas.yview,
            width=8,
            troughcolor=BG,
            bg="#243755",
            activebackground="#32486b",
            highlightthickness=0,
            bd=0,
            relief="flat",
        )
        self._sidebar_canvas.configure(yscrollcommand=self._on_sidebar_scrolled)

        sidebar = tk.Frame(self._sidebar_canvas, bg=BG)
        self._sidebar = sidebar
        self._sidebar_win = self._sidebar_canvas.create_window(
            0, 0, anchor="nw", window=sidebar
        )
        self._sidebar_canvas.bind("<Configure>", self._on_sidebar_canvas_configure)
        sidebar.bind("<Configure>", self._on_sidebar_configure)

        self._build_model_card(sidebar)
        self._build_source_card(sidebar)
        self._build_params_card(sidebar)

        self._sidebar_canvas.bind_all("<MouseWheel>", self._on_sidebar_wheel, add="+")
        self._sidebar_canvas.bind_all("<Button-4>", self._on_sidebar_wheel_linux, add="+")
        self._sidebar_canvas.bind_all("<Button-5>", self._on_sidebar_wheel_linux, add="+")

        viewer = tk.Frame(main, bg=BG)
        viewer.grid(row=0, column=1, sticky="nsew")
        viewer.grid_rowconfigure(1, weight=1)
        viewer.grid_columnconfigure(0, weight=1)
        self._viewer = viewer

        self._build_stats(viewer)
        self._build_viewer(viewer)

        self._build_footer()

    def _on_sidebar_canvas_configure(self, event):
        self._sidebar_canvas.itemconfigure(self._sidebar_win, width=max(1, event.width))
        self._update_sidebar_scroll()

    def _on_sidebar_configure(self, _event=None):
        self._sidebar_canvas.configure(scrollregion=self._sidebar_canvas.bbox("all"))
        self._update_sidebar_scroll()

    def _on_sidebar_scrolled(self, first, last):
        self._sidebar_scroll.set(first, last)
        needed = not (float(first) <= 0.0 and float(last) >= 1.0)
        if needed:
            self._sidebar_scroll.grid(row=0, column=1, sticky="ns")
        else:
            self._sidebar_scroll.grid_remove()
            self._sidebar_canvas.yview_moveto(0.0)

    def _update_sidebar_scroll(self):
        self._sidebar_canvas.configure(scrollregion=self._sidebar_canvas.bbox("all"))
        top = self._sidebar.winfo_reqheight()
        view = self._sidebar_canvas.winfo_height()
        if top > view > 0:
            self._sidebar_scroll.grid(row=0, column=1, sticky="ns")
        else:
            self._sidebar_scroll.grid_remove()

    def _on_sidebar_wheel(self, event):
        try:
            px = self.root.winfo_pointerx()
            py = self.root.winfo_pointery()
            x1 = self._sidebar_canvas.winfo_rootx()
            y1 = self._sidebar_canvas.winfo_rooty()
            if not (x1 <= px <= x1 + self._sidebar_canvas.winfo_width()
                    and y1 <= py <= y1 + self._sidebar_canvas.winfo_height()):
                return
            delta = event.delta
            step = -1 if delta > 0 else 1
            if abs(delta) >= 120:
                step *= max(1, abs(delta) // 120)
            self._sidebar_canvas.yview_scroll(step, "units")
        except tk.TclError:
            pass

    def _on_sidebar_wheel_linux(self, event):
        try:
            px = self.root.winfo_pointerx()
            py = self.root.winfo_pointery()
            x1 = self._sidebar_canvas.winfo_rootx()
            y1 = self._sidebar_canvas.winfo_rooty()
            if not (x1 <= px <= x1 + self._sidebar_canvas.winfo_width()
                    and y1 <= py <= y1 + self._sidebar_canvas.winfo_height()):
                return
            self._sidebar_canvas.yview_scroll(-1 if event.num == 4 else 1, "units")
        except tk.TclError:
            pass

    def _build_header(self):
        header = tk.Frame(self.root, bg=HEADER_BG, height=76)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)
        header.grid_columnconfigure(1, weight=1)

        logo = tk.Canvas(header, width=44, height=44, bg=HEADER_BG, highlightthickness=0, bd=0)
        logo.grid(row=0, column=0, rowspan=2, padx=(18, 12), pady=16)
        rounded_rect(logo, 1, 1, 43, 43, 12, fill="#10243a", outline="#2b4a6b", width=1)
        # 迷你骨架图标
        logo.create_line(22, 15, 22, 27, fill=ACCENT, width=2.4, capstyle="round")
        logo.create_line(13, 20, 31, 20, fill=ACCENT, width=2.4, capstyle="round")
        logo.create_line(13, 20, 9, 29, fill=SUCCESS, width=2.0, capstyle="round")
        logo.create_line(31, 20, 35, 29, fill=SUCCESS, width=2.0, capstyle="round")
        logo.create_line(17, 27, 27, 27, fill=ACCENT, width=2.0, capstyle="round")
        logo.create_line(17, 27, 14, 36, fill=SUCCESS, width=2.0, capstyle="round")
        logo.create_line(27, 27, 30, 36, fill=SUCCESS, width=2.0, capstyle="round")
        for cx, cy, r in ((22, 10, 3.6), (13, 20, 2.0), (31, 20, 2.0), (9, 29, 1.8),
                          (35, 29, 1.8), (17, 27, 1.8), (27, 27, 1.8)):
            logo.create_oval(cx - r, cy - r, cx + r, cy + r, fill=SUCCESS if r < 3 else "#0b1220",
                             outline=SUCCESS if r < 3 else SUCCESS, width=2)

        tk.Label(
            header,
            text=APP_TITLE,
            bg=HEADER_BG,
            fg=TEXT,
            font=(self.font_family, 17, "bold"),
            anchor="w",
        ).grid(row=0, column=1, sticky="sw", pady=(15, 0))
        tk.Label(
            header,
            text="实时姿态检测 · 坐姿分析 · 多人识别",
            bg=HEADER_BG,
            fg=MUTED,
            font=(self.font_family, 9),
            anchor="w",
        ).grid(row=1, column=1, sticky="nw", pady=(1, 15))

        right = tk.Frame(header, bg=HEADER_BG)
        right.grid(row=0, column=2, rowspan=2, sticky="e", padx=(0, 18))
        self.header_status = Pill(
            right,
            text="模型未加载",
            fg="#fca5a5",
            fill="#2c141c",
            outline="#5c2433",
            dot=DANGER,
            font=(self.font_family, 9),
            bg=HEADER_BG,
        )
        self.header_status.pack(side="left", padx=(0, 8))
        Pill(
            right,
            text="v" + APP_VERSION,
            fg=MUTED,
            fill="#111d31",
            outline=BORDER,
            font=(self.font_family, 9),
            bg=HEADER_BG,
        ).pack(side="left")

        line = tk.Frame(self.root, bg=BORDER, height=1)
        # 顶栏底部细分割线（放在 header 内的底部，不占 grid 行）
        line.place(in_=header, relx=0, rely=1.0, relwidth=1.0, anchor="sw")

    def _card_title(self, body, title, hint=None):
        head = tk.Frame(body, bg=PANEL)
        head.pack(fill="x", pady=(0, 8))
        bar = tk.Canvas(head, width=4, height=14, bg=PANEL, highlightthickness=0, bd=0)
        bar.pack(side="left", padx=(0, 7))
        _round_rect_fill(bar, 0, 1, 4, 13, 2, ACCENT)
        tk.Label(
            head,
            text=title,
            bg=PANEL,
            fg=TEXT,
            font=(self.font_family, 11, "bold"),
            anchor="w",
        ).pack(side="left")
        if hint:
            tk.Label(
                head,
                text=hint,
                bg=PANEL,
                fg=DIM,
                font=(self.font_family, 9),
                anchor="e",
            ).pack(side="right")
        return head

    def _make_card(self, parent, title, hint=None):
        card = Card(parent, padding=12, radius=14)
        card.pack(fill="x", pady=(0, 10))
        self._card_title(card.body, title, hint)
        return card.body

    def _build_model_card(self, parent):
        body = self._make_card(parent, "模型", "MODEL")
        row = tk.Frame(body, bg=PANEL)
        row.pack(fill="x")
        tk.Label(
            row,
            text="●",
            bg=PANEL,
            fg=DANGER,
            font=(self.font_family, 10),
        ).pack(side="left", padx=(0, 5))
        self.model_status = tk.Label(
            row,
            text="模型未加载",
            bg=PANEL,
            fg=MUTED,
            font=(self.font_family, 10),
            anchor="w",
        )
        self.model_status.pack(side="left")
        self._model_dot = row.winfo_children()[0]

        controls = tk.Frame(body, bg=PANEL)
        controls.pack(fill="x", pady=(10, 0))
        controls.grid_columnconfigure(0, weight=1)
        self.load_btn = RoundedButton(controls, text="加载模型", command=self.load_model,
                                      kind="primary", height=34)
        self.load_btn.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.device_control = SegmentedControl(
            controls,
            variable=self.device_var,
            options=("自动", "CPU", "GPU"),
            width=150,
            height=34,
        )
        self.device_control.grid(row=0, column=1, sticky="e")
        tk.Label(
            body,
            text="自动优先 GPU / MPS，不可用回退 CPU",
            bg=PANEL,
            fg=DIM,
            font=(self.font_family, 9),
            anchor="w",
        ).pack(fill="x", pady=(7, 0))

    def _build_source_card(self, parent):
        body = self._make_card(parent, "输入源", "SOURCE")
        self.source_label = tk.Label(
            body,
            text="未选择输入源",
            bg=PANEL,
            fg=MUTED,
            font=(self.font_family, 9),
            anchor="w",
        )
        self.source_label.pack(fill="x", pady=(0, 8))

        grid = tk.Frame(body, bg=PANEL)
        grid.pack(fill="x")
        for column in range(3):
            grid.grid_columnconfigure(column, weight=1, uniform="src")
        self.btn_image = RoundedButton(grid, text="图片", command=self.open_image,
                                       kind="secondary", height=34)
        self.btn_image.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.btn_video = RoundedButton(grid, text="视频", command=self.open_video,
                                       kind="secondary", height=34)
        self.btn_video.grid(row=0, column=1, sticky="ew", padx=4)
        self.btn_camera = RoundedButton(grid, text="摄像头", command=self.open_camera,
                                        kind="secondary", height=34)
        self.btn_camera.grid(row=0, column=2, sticky="ew", padx=(4, 0))

        actions = tk.Frame(body, bg=PANEL)
        actions.pack(fill="x", pady=(8, 0))
        actions.grid_columnconfigure(0, weight=1)
        actions.grid_columnconfigure(1, weight=1)
        self.btn_snapshot = RoundedButton(actions, text="保存截图", command=self.save_snapshot,
                                          kind="success", height=34)
        self.btn_snapshot.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.btn_stop = RoundedButton(actions, text="停止", command=self.stop_capture,
                                      kind="danger", height=34)
        self.btn_stop.grid(row=0, column=1, sticky="ew", padx=(4, 0))

    def _build_params_card(self, parent):
        body = self._make_card(parent, "参数", "PARAMS")
        specs = [
            ("conf", "置信度 Conf", self.conf_var, 0.10, 0.90, "{:.2f}", ACCENT),
            ("iou", "重叠度 IOU", self.iou_var, 0.30, 0.95, "{:.2f}", ACCENT),
            ("tilt", "倾斜阈值", self.tilt_var, 0.02, 0.40, "{:.2f}", WARNING),
            ("torso", "驼背阈值", self.torso_var, 5.0, 60.0, "{:.0f}°", WARNING),
            ("neck", "低头阈值", self.neck_var, 10.0, 90.0, "{:.0f}°", WARNING),
        ]
        for index, (key, label, var, low, high, fmt, accent) in enumerate(specs):
            self._add_slider(body, key, label, var, low, high, fmt, accent, index)
        reset_btn = RoundedButton(body, text="↺ 恢复默认", command=self.reset_params,
                                  kind="secondary", height=30)
        reset_btn.pack(fill="x", pady=(7, 0))

    def _add_slider(self, parent, key, label, var, low, high, fmt, accent, index):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=(4 if index else 0, 0))
        top = tk.Frame(row, bg=PANEL)
        top.pack(fill="x")
        tk.Label(
            top,
            text=label,
            bg=PANEL,
            fg="#cbd7ee",
            font=(self.font_family, 10),
        ).pack(side="left")
        value_label = tk.Label(
            top,
            text=fmt.format(var.get()),
            bg="#16253d",
            fg=accent,
            font=(self.font_family, 9, "bold"),
            padx=7,
            pady=1,
        )
        value_label.pack(side="right")
        scale = ModernSlider(row, variable=var, from_=low, to=high,
                             command=lambda _value, k=key: self._on_slider(k), accent=accent)
        scale.pack(fill="x", pady=(1, 0))
        self._value_labels[key] = (value_label, fmt)
        var.trace_add("write", lambda *_args, k=key: self._on_slider(k))

    def _build_stats(self, parent):
        stats = tk.Frame(parent, bg=BG)
        stats.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        for column in range(4):
            stats.grid_columnconfigure(column, weight=1, uniform="stat")
        self.stat_people = StatTile(stats, "检测人数", accent=ACCENT)
        self.stat_people.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.stat_pose = StatTile(stats, "姿态状态", accent=SUCCESS)
        self.stat_pose.grid(row=0, column=1, sticky="ew", padx=(0, 10))
        self.stat_fps = StatTile(stats, "帧率 FPS", accent=WARNING)
        self.stat_fps.grid(row=0, column=2, sticky="ew", padx=(0, 10))
        self.stat_infer = StatTile(stats, "推理耗时", accent="#a78bfa")
        self.stat_infer.grid(row=0, column=3, sticky="ew")
        self.stat_fps.set("—", MUTED)
        self.stat_infer.set("—", MUTED)
        self.stat_people.set("0 人", TEXT)
        self.stat_pose.set("—", MUTED)

    def _build_viewer(self, parent):
        card = Card(parent, padding=12, radius=14, expand=True)
        card.grid(row=1, column=0, sticky="nsew")
        body = card.body
        body.grid_rowconfigure(1, weight=1)
        body.grid_columnconfigure(0, weight=1)

        head = tk.Frame(body, bg=PANEL)
        head.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        tk.Label(
            head,
            text="实时画面",
            bg=PANEL,
            fg=TEXT,
            font=(self.font_family, 11, "bold"),
        ).pack(side="left")
        self.source_pill = Pill(head, text="未选择", fg=MUTED, fill=PANEL_ALT,
                                outline=BORDER, font=(self.font_family, 9), height=22)
        self.source_pill.pack(side="right")

        wrap = tk.Frame(body, bg=VIEWER_BG, highlightbackground="#1b2942", highlightthickness=1)
        wrap.grid(row=1, column=0, sticky="nsew")
        wrap.grid_rowconfigure(0, weight=1)
        wrap.grid_columnconfigure(0, weight=1)
        self.image_label = tk.Label(
            wrap,
            bg=VIEWER_BG,
            fg=MUTED,
            text="等待检测画面\n加载模型后，选择图片 / 视频 / 摄像头",
            font=(self.font_family, 11),
            anchor="center",
            justify="center",
        )
        self.image_label.grid(row=0, column=0, sticky="nsew")
        self.image_label.bind("<Configure>", self._on_viewer_resize)

        result = tk.Frame(body, bg=PANEL)
        result.grid(row=2, column=0, sticky="ew", pady=(10, 0))

        result_top = tk.Frame(result, bg=PANEL)
        result_top.pack(fill="x")
        self.result_dot = tk.Canvas(result_top, width=12, height=12, bg=PANEL,
                                    highlightthickness=0, bd=0)
        self.result_dot.pack(side="left", padx=(0, 7))
        self._draw_result_dot(MUTED)
        self.detail_label = tk.Label(
            result_top,
            text="",
            bg=PANEL,
            fg=DIM,
            font=(self.font_family, 9),
            anchor="e",
        )
        self.detail_label.pack(side="right", padx=(8, 0))
        self.result_label = tk.Label(
            result_top,
            text="姿态：无",
            bg=PANEL,
            fg=MUTED,
            font=(self.font_family, 14, "bold"),
            anchor="w",
        )
        self.result_label.pack(side="left", fill="x", expand=True)

        metrics = tk.Frame(result, bg=PANEL)
        metrics.pack(fill="x", pady=(8, 0))
        for column in range(3):
            metrics.grid_columnconfigure(column, weight=1, uniform="metric")
        self.chip_neck = MetricChip(metrics, "颈部角度")
        self.chip_neck.grid(row=0, column=0, sticky="ew", padx=(0, 16))
        self.chip_torso = MetricChip(metrics, "躯干角度")
        self.chip_torso.grid(row=0, column=1, sticky="ew", padx=(0, 16))
        self.chip_tilt = MetricChip(metrics, "肩部倾斜")
        self.chip_tilt.grid(row=0, column=2, sticky="ew")
        self._reset_chips()

    def _build_footer(self):
        footer = tk.Frame(self.root, bg=FOOTER_BG, height=32)
        footer.grid(row=2, column=0, sticky="ew")
        footer.pack_propagate(False)
        tk.Frame(footer, bg="#142136", height=1).pack(fill="x", side="top")
        tk.Label(
            footer,
            text="●",
            bg=FOOTER_BG,
            fg=ACCENT,
            font=(self.font_family, 8),
        ).pack(side="left", padx=(16, 4))
        tk.Label(
            footer,
            textvariable=self.status_var,
            bg=FOOTER_BG,
            fg="#cbd5e1",
            font=(self.font_family, 9),
            anchor="w",
        ).pack(side="left")
        tk.Label(
            footer,
            text="Ctrl+S 截图  ·  Esc 停止  ·  " + "v" + APP_VERSION,
            bg=FOOTER_BG,
            fg=DIM,
            font=(self.font_family, 9),
            anchor="e",
        ).pack(side="right", padx=16)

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
        self.device_control.config(
            state="disabled" if (self._loading or self.video_running or self._busy) else "normal"
        )

    def _set_source_text(self, text):
        self.source_var.set(text)
        display = text if len(text) <= 22 else text[:21] + "…"
        self.source_label.config(text="当前：" + display)
        self.source_pill.set(display)

    def _set_header_status(self, text, fg, fill, outline, dot):
        try:
            self.header_status.set(text, fg=fg, fill=fill, outline=outline, dot=dot)
        except tk.TclError:
            pass

    def _draw_result_dot(self, color):
        try:
            self.result_dot.delete("all")
            self.result_dot.create_oval(1, 1, 11, 11, fill=color, outline=color)
        except tk.TclError:
            pass

    def _reset_chips(self):
        self.chip_neck.update_chip("颈部角度 · 上限 —", "—", 0.0, MUTED)
        self.chip_torso.update_chip("躯干角度 · 上限 —", "—", 0.0, MUTED)
        self.chip_tilt.update_chip("肩部倾斜 · 上限 —", "—", 0.0, MUTED)

    # ------------------------------------------------------------ 模型加载
    def load_model(self):
        if self._loading:
            return
        if self.video_running or self._busy:
            messagebox.showinfo("提示", "请先停止当前播放/处理，再加载模型。")
            return
        self._loading = True
        self.load_btn.config(text="加载中…")
        self.model_status.config(text="正在加载模型…", fg=WARNING)
        self._model_dot.config(fg=WARNING)
        self._set_header_status("正在加载模型", fg=WARNING, fill="#2a2310",
                                outline="#5a4720", dot=WARNING)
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
        self.model_status.config(text="模型已加载 · " + label, fg=SUCCESS)
        self._model_dot.config(fg=SUCCESS)
        self._set_header_status("模型已加载 · " + label, fg="#86efac", fill="#10352a",
                                outline="#1f5a45", dot=SUCCESS)
        self.status_var.set("模型已加载，选择输入源开始检测")
        self._refresh_controls()

    def _on_model_error(self, message):
        self._loading = False
        if self.pose_estimator is None:
            self.load_btn.config(text="加载模型")
            self.model_status.config(text="模型加载失败", fg=DANGER)
            self._model_dot.config(fg=DANGER)
            self._set_header_status("模型加载失败", fg="#fca5a5", fill="#2c141c",
                                    outline="#5c2433", dot=DANGER)
            self.status_var.set("模型加载失败")
        else:
            self.load_btn.config(text="重新加载模型")
            self.model_status.config(text="加载失败，继续使用旧模型", fg=WARNING)
            self._model_dot.config(fg=WARNING)
            self._set_header_status("使用已有模型", fg=WARNING, fill="#2a2310",
                                    outline="#5a4720", dot=WARNING)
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
        self.stat_fps.set("—", MUTED)
        self.stat_infer.set("%.0f ms" % elapsed_ms, "#c4b5fd")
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
        self.stat_fps.set("—", MUTED)
        self.stat_infer.set("—", MUTED)
        self.stat_people.set("0 人", TEXT)
        self.stat_pose.set("—", MUTED)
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
        self.stat_fps.set("%.1f" % fps if fps > 0 else "—", WARNING if fps > 0 else MUTED)
        self.stat_infer.set("%.0f ms" % elapsed_ms, "#c4b5fd")
        self.status_var.set("正在运行：" + source)

    def _on_capture_finished(self, source, natural_end):
        self.video_running = False
        self.cap = None
        self.video_thread = None
        self.status_var.set("视频播放结束" if natural_end else "已停止：" + source)
        self.stat_fps.set("—", MUTED)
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
            self._draw_result_dot(MUTED)
            self.stat_people.set("0 人", TEXT)
            self.stat_pose.set("无人", MUTED)
            self._reset_chips()
            return
        labels = [analysis.label for analysis in analyses]
        counts = Counter(labels)
        parts = [
            ("%s ×%d" % (label, amount)) if amount > 1 else label
            for label, amount in counts.items()
        ]
        if len(parts) > 3:
            summary = " · ".join(parts[:2]) + " 等%d类" % len(parts)
        else:
            summary = " · ".join(parts)
        color = SUCCESS
        if any(label in ("左侧斜", "右侧斜") for label in labels):
            color = DANGER
        elif any(label in ("低头", "驼背") for label in labels):
            color = WARNING
        elif any(label in ("未知", "坐姿(关键点不足)") for label in labels):
            color = MUTED
        self.result_label.config(text="检测到 %d 人 · %s" % (count, summary), fg=color)
        self._draw_result_dot(color)
        if count == 1:
            detail = format_metrics(analyses[0])
        else:
            detail = "多人检测：角度指标取第一人" if analyses[0].neck_angle is not None else ""
        self.detail_label.config(text=detail)
        self.stat_people.set("%d 人" % count, ACCENT)
        if count == 1:
            self.stat_pose.set(analyses[0].label, color)
        else:
            priority = ("左侧斜", "右侧斜", "驼背", "低头", "未知", "坐姿(关键点不足)")
            worst = next((p for p in priority if p in labels), labels[0])
            self.stat_pose.set("多人 · " + worst, color)

        # 指标条：以第一个人的角度 / 当前阈值显示占比
        analysis = analyses[0]
        neck_limit = max(1e-6, float(self.neck_var.get()))
        torso_limit = max(1e-6, float(self.torso_var.get()))
        tilt_limit = max(1e-6, float(self.tilt_var.get()))
        if analysis.neck_angle is not None:
            ratio = analysis.neck_angle / neck_limit
            chip_color = SUCCESS if ratio <= 1.0 else WARNING
            self.chip_neck.update_chip(
                "颈部角度 · 上限 %.0f°" % neck_limit,
                "%.1f°" % analysis.neck_angle,
                min(1.0, ratio),
                chip_color,
            )
        else:
            self.chip_neck.update_chip("颈部角度 · 上限 %.0f°" % neck_limit, "—", 0.0, MUTED)
        if analysis.torso_angle is not None:
            ratio = analysis.torso_angle / torso_limit
            chip_color = SUCCESS if ratio <= 1.0 else WARNING
            self.chip_torso.update_chip(
                "躯干角度 · 上限 %.0f°" % torso_limit,
                "%.1f°" % analysis.torso_angle,
                min(1.0, ratio),
                chip_color,
            )
        else:
            self.chip_torso.update_chip("躯干角度 · 上限 %.0f°" % torso_limit, "—", 0.0, MUTED)
        if analysis.shoulder_tilt_ratio is not None:
            ratio = abs(analysis.shoulder_tilt_ratio) / tilt_limit
            chip_color = SUCCESS if ratio <= 1.0 else DANGER
            self.chip_tilt.update_chip(
                "肩部倾斜 · 上限 ±%.2f" % tilt_limit,
                "%+.2f" % analysis.shoulder_tilt_ratio,
                min(1.0, ratio),
                chip_color,
            )
        else:
            self.chip_tilt.update_chip("肩部倾斜 · 上限 ±%.2f" % tilt_limit, "—", 0.0, MUTED)

    def _render_current(self):
        self._resize_after_id = None
        with self._last_frame_lock:
            frame = self._last_frame
        if frame is None:
            try:
                self.image_label.configure(
                    image="", text="等待检测画面\n加载模型后，选择图片 / 视频 / 摄像头"
                )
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
