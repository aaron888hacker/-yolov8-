"""姿态角度逻辑的单元测试（不需要模型 / 摄像头）。"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pose_logic import (  # noqa: E402
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    analyze_pose,
    angle_to_vertical,
    calculate_angle,
    determine_base_pose,
    format_metrics,
)


def point(x, y, confidence=0.99):
    return (float(x), float(y), float(confidence))


def sitting_person():
    """一个正坐的人：膝盖弯曲、双肩水平、头在肩膀正上方。"""
    person = [point(0, 0) for _ in range(17)]
    person[0] = point(100, 90)
    person[1] = point(95, 85)
    person[2] = point(105, 85)
    person[LEFT_EAR] = point(95, 85)
    person[RIGHT_EAR] = point(105, 85)
    person[LEFT_SHOULDER] = point(80, 120)
    person[RIGHT_SHOULDER] = point(120, 120)
    person[LEFT_HIP] = point(85, 200)
    person[RIGHT_HIP] = point(115, 200)
    person[LEFT_KNEE] = point(160, 240)
    person[RIGHT_KNEE] = point(200, 240)
    person[LEFT_ANKLE] = point(160, 300)
    person[RIGHT_ANKLE] = point(200, 300)
    return person


class AngleTests(unittest.TestCase):
    def test_calculate_angle(self):
        self.assertAlmostEqual(calculate_angle((0, 0), (0, 1), (1, 1)), 90.0, places=2)

    def test_angle_to_vertical(self):
        self.assertAlmostEqual(angle_to_vertical((0, -1)), 0.0, places=2)
        self.assertAlmostEqual(angle_to_vertical((0, 1)), 0.0, places=2)
        self.assertAlmostEqual(angle_to_vertical((1, 0)), 90.0, places=2)
        self.assertAlmostEqual(angle_to_vertical((1, 1)), 45.0, places=2)


class PoseTests(unittest.TestCase):
    def test_normal_sitting(self):
        result = analyze_pose(sitting_person())
        self.assertEqual(result.label, "正常坐姿")
        self.assertTrue(result.is_sitting)
        self.assertTrue(result.valid)
        self.assertAlmostEqual(result.neck_angle, 0.0, places=1)
        self.assertAlmostEqual(result.torso_angle, 0.0, places=1)
        self.assertAlmostEqual(result.shoulder_tilt_ratio, 0.0, places=2)

    def test_bowed_head(self):
        person = sitting_person()
        person[LEFT_EAR] = point(140, 105)
        person[RIGHT_EAR] = point(150, 105)
        result = analyze_pose(person)
        self.assertEqual(result.label, "低头")
        self.assertGreater(result.neck_angle, 40.0)

    def test_hunchback(self):
        person = sitting_person()
        person[LEFT_SHOULDER] = point(145, 140)
        person[RIGHT_SHOULDER] = point(185, 140)
        person[LEFT_EAR] = point(160, 110)
        person[RIGHT_EAR] = point(170, 110)
        result = analyze_pose(person)
        self.assertEqual(result.label, "驼背")
        self.assertGreater(result.torso_angle, 20.0)

    def test_left_tilt(self):
        person = sitting_person()
        person[LEFT_SHOULDER] = point(80, 140)
        person[RIGHT_SHOULDER] = point(120, 120)
        person[LEFT_EAR] = point(95, 110)
        person[RIGHT_EAR] = point(105, 110)
        result = analyze_pose(person)
        self.assertEqual(result.label, "左侧斜")
        self.assertGreater(result.shoulder_tilt_ratio, 0.1)

    def test_right_tilt(self):
        person = sitting_person()
        person[LEFT_SHOULDER] = point(80, 120)
        person[RIGHT_SHOULDER] = point(120, 140)
        person[LEFT_EAR] = point(95, 110)
        person[RIGHT_EAR] = point(105, 110)
        result = analyze_pose(person)
        self.assertEqual(result.label, "右侧斜")
        self.assertLess(result.shoulder_tilt_ratio, -0.1)

    def test_low_confidence(self):
        person = sitting_person()
        person[LEFT_SHOULDER] = point(80, 120, confidence=0.1)
        result = analyze_pose(person)
        self.assertEqual(result.label, "坐姿(关键点不足)")
        self.assertFalse(result.valid)

    def test_unknown_when_legs_missing(self):
        person = sitting_person()
        person[LEFT_ANKLE] = point(160, 300, confidence=0.1)
        result = analyze_pose(person)
        self.assertEqual(result.label, "未知")
        self.assertFalse(result.is_sitting)

    def test_standing(self):
        person = sitting_person()
        person[LEFT_KNEE] = point(85, 250)
        person[RIGHT_KNEE] = point(115, 250)
        person[LEFT_ANKLE] = point(85, 300)
        person[RIGHT_ANKLE] = point(115, 300)
        self.assertEqual(determine_base_pose(person), "站立")
        result = analyze_pose(person)
        self.assertEqual(result.label, "站立")
        self.assertFalse(result.is_sitting)

    def test_thresholds_are_configurable(self):
        person = sitting_person()
        person[LEFT_EAR] = point(140, 105)
        person[RIGHT_EAR] = point(150, 105)
        self.assertEqual(analyze_pose(person, neck_threshold=90.0).label, "正常坐姿")
        self.assertEqual(analyze_pose(person, neck_threshold=40.0).label, "低头")

    def test_format_metrics(self):
        result = analyze_pose(sitting_person())
        text = format_metrics(result)
        self.assertIn("颈部", text)
        self.assertIn("躯干", text)
        self.assertIn("肩差", text)


if __name__ == "__main__":
    unittest.main()
