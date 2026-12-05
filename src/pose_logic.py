"""纯姿态分析逻辑（不依赖 GUI / Ultralytics）。

把这些函数单独放在这里，方便单元测试，也避免在调试角度逻辑时
反复加载模型。所有关键点均按 COCO-17 顺序，坐标为图像坐标
（x 向右，y 向下）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

# COCO-17 关键点索引
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16

DEFAULT_CONF_THRESHOLD = 0.3
LEG_KEYPOINTS = (
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
)
SITTING_KEYPOINTS = (
    LEFT_EAR,
    RIGHT_EAR,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_HIP,
    RIGHT_HIP,
)

Point = Tuple[float, float]


@dataclass
class PoseAnalysis:
    """一次姿态分析的完整结果。"""

    label: str
    base_pose: str
    neck_angle: Optional[float] = None
    torso_angle: Optional[float] = None
    shoulder_tilt_ratio: Optional[float] = None
    is_sitting: bool = False
    valid: bool = True


def _point(keypoint: Sequence[float]) -> Point:
    return (float(keypoint[0]), float(keypoint[1]))


def _confidence(keypoint: Sequence[float]) -> float:
    return float(keypoint[2]) if len(keypoint) > 2 else 1.0


def _midpoint(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def angle_between(v1: Point, v2: Point) -> float:
    """返回两个二维向量的夹角（0–180°），零向量返回 0。"""
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_theta = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def calculate_angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """计算 a-b-c 的夹角（b 为顶点）。"""
    return angle_between(
        (_point(a)[0] - _point(b)[0], _point(a)[1] - _point(b)[1]),
        (_point(c)[0] - _point(b)[0], _point(c)[1] - _point(b)[1]),
    )


def angle_to_vertical(vec: Point) -> float:
    """向量与竖直方向的夹角：0° 完全竖直，90° 水平。

    同时兼容朝上/朝下的向量，因此不会把“肩膀在髋部上方”误判成 180°。
    """
    return math.degrees(math.atan2(abs(vec[0]), abs(vec[1])))


def determine_base_pose(
    keypoints: Optional[Sequence[Sequence[float]]],
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
) -> str:
    """根据腿部关键点判断站立 / 坐姿 / 微屈 / 深蹲等基础姿态。"""
    if keypoints is None or len(keypoints) < 17:
        return "未知"
    if any(_confidence(keypoints[i]) < conf_threshold for i in LEG_KEYPOINTS):
        return "未知"

    left_hip = _point(keypoints[LEFT_HIP])
    right_hip = _point(keypoints[RIGHT_HIP])
    left_knee = _point(keypoints[LEFT_KNEE])
    right_knee = _point(keypoints[RIGHT_KNEE])
    left_ankle = _point(keypoints[LEFT_ANKLE])
    right_ankle = _point(keypoints[RIGHT_ANKLE])

    left_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
    right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)
    avg_knee_angle = (left_knee_angle + right_knee_angle) / 2.0

    hip_y = (left_hip[1] + right_hip[1]) / 2.0
    knee_y = (left_knee[1] + right_knee[1]) / 2.0
    knee_below_hip = knee_y > hip_y

    if avg_knee_angle < 125:
        if knee_below_hip:
            if avg_knee_angle < 90:
                return "深蹲"
            return "坐姿 (低角度)"
        return "坐姿"
    if avg_knee_angle < 160:
        return "微屈/倚靠"
    if knee_below_hip:
        return "站立"
    return "坐姿 (腿伸直)"


def analyze_pose(
    keypoints: Optional[Sequence[Sequence[float]]],
    tilt_threshold: float = 0.10,
    torso_threshold: float = 20.0,
    neck_threshold: float = 40.0,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
) -> PoseAnalysis:
    """综合判断坐姿，返回标签与角度指标。

    角度按“与竖直方向的夹角”计算：
    - 颈部：双耳中点 -> 双肩中点
    - 躯干：双肩中点 -> 双髋中点
    - 侧倾：左右肩高度差 / 肩宽
    """
    base_pose = determine_base_pose(keypoints, conf_threshold)
    is_sitting = "坐姿" in base_pose
    if not is_sitting:
        return PoseAnalysis(
            label=base_pose,
            base_pose=base_pose,
            is_sitting=False,
            valid=base_pose != "未知",
        )

    if keypoints is None or len(keypoints) < 17:
        return PoseAnalysis(
            label="坐姿(关键点不足)",
            base_pose=base_pose,
            is_sitting=True,
            valid=False,
        )
    if any(_confidence(keypoints[i]) < conf_threshold for i in SITTING_KEYPOINTS):
        return PoseAnalysis(
            label="坐姿(关键点不足)",
            base_pose=base_pose,
            is_sitting=True,
            valid=False,
        )

    left_ear = _point(keypoints[LEFT_EAR])
    right_ear = _point(keypoints[RIGHT_EAR])
    left_shoulder = _point(keypoints[LEFT_SHOULDER])
    right_shoulder = _point(keypoints[RIGHT_SHOULDER])
    left_hip = _point(keypoints[LEFT_HIP])
    right_hip = _point(keypoints[RIGHT_HIP])

    ear_mid = _midpoint(left_ear, right_ear)
    shoulder_mid = _midpoint(left_shoulder, right_shoulder)
    hip_mid = _midpoint(left_hip, right_hip)

    neck_vec = (ear_mid[0] - shoulder_mid[0], ear_mid[1] - shoulder_mid[1])
    torso_vec = (shoulder_mid[0] - hip_mid[0], shoulder_mid[1] - hip_mid[1])
    neck_angle = angle_to_vertical(neck_vec)
    torso_angle = angle_to_vertical(torso_vec)

    shoulder_diff = left_shoulder[1] - right_shoulder[1]
    shoulder_width = math.hypot(
        left_shoulder[0] - right_shoulder[0],
        left_shoulder[1] - right_shoulder[1],
    )
    tilt_ratio = shoulder_diff / (shoulder_width + 1e-6)

    # 图像 y 向下：左肩 y 更大 = 左肩更低 = 身体向左侧倾。
    if abs(tilt_ratio) > tilt_threshold:
        label = "左侧斜" if tilt_ratio > 0 else "右侧斜"
    elif torso_angle > torso_threshold:
        label = "驼背"
    elif neck_angle > neck_threshold:
        label = "低头"
    else:
        label = "正常坐姿"

    return PoseAnalysis(
        label=label,
        base_pose=base_pose,
        neck_angle=neck_angle,
        torso_angle=torso_angle,
        shoulder_tilt_ratio=tilt_ratio,
        is_sitting=True,
        valid=True,
    )


def format_metrics(analysis: PoseAnalysis) -> str:
    """把角度指标格式化成一行 UI 文案。"""
    parts = []
    if analysis.neck_angle is not None:
        parts.append("颈部 %.1f°" % analysis.neck_angle)
    if analysis.torso_angle is not None:
        parts.append("躯干 %.1f°" % analysis.torso_angle)
    if analysis.shoulder_tilt_ratio is not None:
        parts.append("肩差 %+.2f" % analysis.shoulder_tilt_ratio)
    return " · ".join(parts)
