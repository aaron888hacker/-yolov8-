# 🧍‍♂️ YOLOv8-Pose 实时姿态检测系统

[简体中文](README.md) · [English](README.en-US.md)

当前开发版：**v1.3.0**

<p align="center">
  <a href="https://github.com/aaron888hacker/-yolov8-/stargazers"><img src="https://img.shields.io/github/stars/aaron888hacker/-yolov8-?style=flat-square&logo=github" alt="Stars"/></a>
  <a href="https://github.com/aaron888hacker/-yolov8-/releases/latest"><img src="https://img.shields.io/github/v/release/aaron888hacker/-yolov8-?style=flat-square" alt="Latest release"/></a>
  <img src="https://img.shields.io/badge/python-3.8%2B-blue?style=flat-square&logo=python" alt="Python 3.8+"/>
  <img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="MIT License"/>
  <a href="https://github.com/aaron888hacker/-yolov8-/actions/workflows/daily-check.yml"><img src="https://github.com/aaron888hacker/-yolov8-/actions/workflows/daily-check.yml/badge.svg" alt="Code check"/></a>
</p>

<p align="center"><strong>开箱即用的 YOLOv8-Pose 坐姿识别 GUI</strong><br/>图片 / 视频 / 摄像头实时检测 17 个关键点，自动判断正常坐姿、低头、驼背、左右侧倾</p>

> **为什么值得 Star？** 不需要训练、不需要 GPU，装完依赖就能跑；角度计算、骨架绘制、多人检测、中文标签分别封装在 `src/pose_logic.py` 与 `src/main.py` 里，并附带单元测试。如果它帮你省下了搭环境和调阈值的时间，点个 Star 就是最好的支持。

## ⚡ 快速开始

```bash
pip install -r requirements.txt
python src/main.py
```

> Python 3.8+。模型与字体会自动按仓库根目录解析，从任意工作目录启动也可以。

![界面预览](interface.png)

> 界面示意图（旧版布局）。当前版本已升级为深色仪表盘界面：分栏卡片布局、顶部指标卡与姿态进度条，实际界面以运行版本为准。

---

![English Readme](https://github.com/aaron888hacker/-yolov8-/blob/main/README.en-US.md)

## 📌 功能特点

- 🖼️ **多种输入源**：图片、摄像头、本地视频文件（.mp4/.avi/.mov）
- 🧠 **高精度姿态估计**：基于 YOLOv8-pose，支持 17 个 COCO 关键点
- 🎯 **精细坐姿分析**：
  - 正常坐姿
  - 低头（颈部弯曲角度）
  - 驼背（躯干前倾角度）
  - 左侧斜 / 右侧斜（肩膀高度差）
- 🖥️ **好看又好用的 GUI**：深色仪表盘分栏布局，顶部实时显示人数 / 姿态 / FPS / 推理耗时，画面底部展示角度进度条，自定义圆角按钮与滑条，支持保存截图（Ctrl+S）
- 🚀 **实时性能**：视频按原始帧率播放，摄像头模式做了帧率控制
- 👥 **多人检测**：支持画面中多个人体同时识别与标注

---

## 📦 安装与依赖

### 环境要求
- Python 3.8 或更高版本
- 建议使用 Anaconda 或虚拟环境

### 安装步骤

1. **克隆仓库**
   ```bash
   git clone https://github.com/aaron888hacker/-yolov8-.git
   cd -yolov8-
   ```

2. **安装依赖包**
   ```bash
   pip install -r requirements.txt
   ```
   `requirements.txt` 内容：
   ```
   ultralytics>=8.0.0
   opencv-python>=4.5.0
   numpy>=1.21.0
   Pillow>=9.0.0
   ```

3. **下载预训练模型**  
   将 `yolov8n-pose.pt`（或 `yolov8s-pose.pt` / `yolov8m-pose.pt`）放入项目根目录。  
   下载地址：[Ultralytics Assets](https://github.com/ultralytics/assets/releases)

---

## 🚀 快速开始

1. **运行 GUI**
   ```bash
   python src/main.py
   ```

   > 请在仓库根目录运行，确保 `yolov8n-pose.pt` 与 `times.ttf` 的相对路径有效。

2. **加载模型**：点击 `Load Model`，等待提示“Model loaded”。

3. **选择输入源**：
   - **图片**：`Open Image` → 选择一张包含人物的图片
   - **视频文件**：`Open Video` → 选择 .mp4/.avi 文件
   - **摄像头**：`Start Camera` → 打开默认摄像头

4. **调节阈值**（实时生效）：
   - `Conf`：检测置信度（降低可识别更小/模糊的人体）
   - `Tilt thresh`：身体侧倾判断灵敏度
   - `Hunch (°)`：驼背角度阈值（大于此值判为驼背）
   - `Bowed (°)`：低头角度阈值（大于此值判为低头）

5. **停止**：点击 `Stop` 关闭当前视频/摄像头。

---

## ⚙️ 配置与自定义

### 修改默认模型
在 `src/main.py` 顶部修改 `DEFAULT_MODEL`：
```python
DEFAULT_MODEL = ROOT / 'yolov8m-pose.pt'   # 改用 medium 模型提升精度
```

### 提高小目标检测能力
在 `src/main.py` 的 `YOLOv8Pose.process_frame` 中给 `model.predict` 增加 `imgsz` 参数：
```python
results = self.model.predict(..., imgsz=1280)  # 默认 640
```
> 注意：更高的分辨率会增加 GPU/CPU 负载。

### 添加新的姿态类别
修改 `src/pose_logic.py` 中的 `analyze_pose` / `determine_base_pose`，并同步更新 `tests/test_pose_logic.py`。

### 启用中文标签
默认已使用 PIL + 仓库内中文字体绘制标签，无需额外配置。若字体缺失，会回退到系统字体或 Pillow 默认字体。

---

## 📂 文件结构

```
.
├── src/
│   ├── main.py            # GUI、模型封装、绘制
│   ├── pose_logic.py      # 纯姿态角度逻辑（可单测）
│   └── __init__.py
├── tests/
│   └── test_pose_logic.py # 角度/坐姿判断单元测试
├── debug_pose.py          # 姿态特征调试脚本
├── yolov8n-pose.pt        # 预训练模型
├── requirements.txt       # 依赖列表（带版本上限）
├── times.ttf / STSONG.TTF # 中文字体
├── res.json               # 单次检测结果示例
├── docs/index.html        # GitHub Pages 项目主页
├── .github/workflows/     # 语法检查 + 单元测试
├── README.md              # 中文说明（本文件）
└── README.en-US.md        # English README
```

---

## 📊 姿态标签说明

| 标签（英文）        | 含义           | 判断依据                     |
|-------------------|----------------|-----------------------------|
| standing          | 站立          | 膝盖伸直，髋部高于膝盖       |
| sitting           | 坐姿（标准）    | 膝盖弯曲，髋部高于膝盖       |
| sitting_low       | 低坐姿         | 膝盖弯曲且位置较低          |
| leaning           | 微屈/倚靠      | 膝盖角度在125~160之间       |
| normal sitting    | 正常坐姿       | 坐姿且各角度在正常范围内      |
| bowed head        | 低头          | 颈部弯曲角度 > 阈值          |
| hunchback         | 驼背          | 躯干前倾角度 > 阈值          |
| left tilt         | 身体左侧斜     | 右肩高于左肩                |
| right tilt        | 身体右侧斜     | 左肩高于右肩                |
| squat             | 深蹲          | 膝盖角度 < 90°             |
| unknown           | 无法判断       | 关键点置信度不足            |

---

## 🧪 运行测试

```bash
python -m unittest discover -s tests -v
# 或
pytest -q
```

测试只依赖标准库，不需要加载模型或摄像头。

---

## 🧪 测试环境

- OS: Windows 10/11, macOS 13+, Ubuntu 20.04
- Python: 3.10 / 3.11
- GPU: NVIDIA RTX 3060 (可选，CPU 也可运行)
- 摄像头: 普通 USB 摄像头 / 笔记本内置摄像头

---

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request。如果您想添加新功能（如姿态记录、报警提示等），请先开 Issue 讨论。

---

## 📄 许可证

本项目采用 [MIT 许可证](LICENSE)。

---

## 🙏 致谢

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) – 提供强大的姿态估计模型
- [OpenCV](https://opencv.org/) – 图像处理
- [Pillow](https://python-pillow.org/) – 图像显示

---
## Star History

<a href="https://www.star-history.com/?repos=aaron888hacker%2F-yolov8-&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=aaron888hacker/-yolov8-&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=aaron888hacker/-yolov8-&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=aaron888hacker/-yolov8-&type=date&legend=top-left" />
 </picture>
</a>

## 📝 更新日志

### v1.3.0

- 界面升级为深色仪表盘风格：圆角卡片布局、自绘姿态骨架 Logo、模型状态胶囊
- 自绘圆角按钮（悬停 / 按下 / 禁用态）、分段选择器（自动 / CPU / GPU）、圆角滑条（彩色进度 + 数值徽标 + 方向键微调）
- 顶部指标卡：检测人数、姿态状态、FPS、推理耗时
- 画面底部新增颈部 / 躯干 / 肩部倾斜的阈值进度条，超标自动变色
- 标注画面升级：半透明圆角框、带阴影骨架线、双层关键点、圆角中文标签
- 侧栏支持滚动，小窗口下可看到全部参数；长文本自动缩放 / 截断
- 新增 `Ctrl+S` 保存截图快捷键（macOS 同时支持 `⌘S`）
- 姿态算法、模型与坐姿类别保持不变

### v1.2.0

- 新增视频文件输入，补齐图片 / 视频 / 摄像头三种输入源
- 修复竖直站立或正坐被误判为驼背、低头的问题（角度改为相对竖直方向计算）
- 修复左右侧倾标签与肩高差方向相反的问题
- 关键点置信度检查扩展到耳、肩、髋，减少低质量关键点导致的误判
- GUI 重做：分栏布局、实时阈值数值、FPS / 推理耗时 / 人数、截图保存
- 摄像头/视频线程改为队列通信，修复跨线程访问 Tk 变量的问题
- 图片读取支持中文路径与 EXIF 方向
- 模型/字体路径改为相对仓库根目录，支持从任意工作目录启动
- 依赖增加版本上限，新增单元测试并接入 CI

---

## 🔗 相关项目

- [DeepSeek-web2api](https://github.com/aaron888hacker/DeepSeek-web2api) — 把 DeepSeek 网页版封装成 OpenAI / Anthropic 兼容 API，支持流式输出、思维链与 Function Calling。

## 📧 联系方式

如有问题或建议，请通过 [GitHub Issues](https://github.com/aaron888hacker/-yolov8-/issues) 反馈。

---

**⭐ 如果这个项目对你有帮助，欢迎给个 Star！**
