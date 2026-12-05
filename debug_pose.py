"""姿态特征调试脚本：打印关键点角度和最终坐姿判断。

用法：
    python debug_pose.py 图片1.jpg 图片2.jpg
"""
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pose_logic import analyze_pose, determine_base_pose, format_metrics  # noqa: E402


class PoseDebugger:
    def __init__(self, model_path=None):
        self.model_path = Path(model_path) if model_path else ROOT / "yolov8n-pose.pt"
        if not self.model_path.exists():
            raise FileNotFoundError("找不到模型文件：%s" % self.model_path)
        self.model = YOLO(str(self.model_path))

    @staticmethod
    def extract_features(keypoints):
        """从 17 个关键点中提取核心特征，用于观察坐姿/站姿差异。"""
        if keypoints is None or keypoints.shape != (17, 3):
            return {}

        def angle_between(v1, v2):
            norm = np.linalg.norm(v1) * np.linalg.norm(v2)
            if norm < 1e-6:
                return 0.0
            return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / norm, -1, 1))))

        hip_center = (keypoints[11][:2] + keypoints[12][:2]) / 2
        knee_center = (keypoints[13][:2] + keypoints[14][:2]) / 2
        ankle_center = (keypoints[15][:2] + keypoints[16][:2]) / 2
        shoulder_center = (keypoints[5][:2] + keypoints[6][:2]) / 2

        spine_vector = shoulder_center - hip_center
        spine_angle = (
            float(np.degrees(np.arctan2(abs(spine_vector[0]), abs(spine_vector[1]))))
            if abs(spine_vector[1]) > 1e-6
            else 90.0
        )
        knee_angle_left = angle_between(
            keypoints[11][:2] - keypoints[13][:2],
            keypoints[15][:2] - keypoints[13][:2],
        )
        knee_angle_right = angle_between(
            keypoints[12][:2] - keypoints[14][:2],
            keypoints[16][:2] - keypoints[14][:2],
        )
        avg_knee_angle = (knee_angle_left + knee_angle_right) / 2

        hip_y = float(hip_center[1])
        knee_y = float(knee_center[1])
        ankle_y = float(ankle_center[1])
        return {
            "spine_angle": spine_angle,
            "avg_knee_angle": avg_knee_angle,
            "knee_to_hip_ratio": knee_y / hip_y if hip_y > 0 else 1.0,
            "ankle_to_knee_ratio": ankle_y / knee_y if knee_y > 0 else 1.0,
            "hip_y": hip_y,
            "knee_y": knee_y,
            "ankle_y": ankle_y,
        }

    def debug_image(self, img_path):
        img_path = Path(img_path)
        print("\n=== 调试图片: %s ===" % img_path)
        if not img_path.exists():
            print("  文件不存在，已跳过。")
            return
        results = self.model.predict(str(img_path), verbose=False)
        for result in results:
            if result.keypoints is None or result.boxes is None:
                continue
            for index in range(len(result.boxes)):
                keypoints = result.keypoints.data[index].cpu().numpy()
                features = self.extract_features(keypoints)
                analysis = analyze_pose(keypoints)
                base_pose = determine_base_pose(keypoints)

                print("\n人物 %d:" % (index + 1))
                print("  置信度: %.3f" % float(result.boxes.conf[index]))
                print("  基础姿态: %s" % base_pose)
                print("  细分类: %s" % analysis.label)
                print("  指标: %s" % (format_metrics(analysis) or "-"))
                for key, value in features.items():
                    if "angle" in key:
                        print("    %s: %.1f°" % (key, value))
                    elif "ratio" in key:
                        print("    %s: %.2f" % (key, value))
                    elif "_y" in key:
                        print("    %s: %.0f (像素)" % (key, value))


if __name__ == "__main__":
    images = sys.argv[1:] or ["stand.png", "sit.png"]
    debugger = PoseDebugger()
    for image in images:
        debugger.debug_image(image)
