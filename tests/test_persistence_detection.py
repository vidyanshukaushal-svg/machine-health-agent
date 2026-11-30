
import unittest

from src.persistence_detection import detect_persistent_warning


class TestPersistenceDetection(unittest.TestCase):

    def test_one_anomaly(self):
        statuses = ["Anomaly Detected"]
        self.assertEqual(
            detect_persistent_warning(statuses),
            "No Persistent Warning"
        )

    def test_two_anomalies(self):
        statuses = ["Anomaly Detected", "Anomaly Detected"]
        self.assertEqual(
            detect_persistent_warning(statuses),
            "No Persistent Warning"
        )

    def test_three_consecutive_anomalies(self):
        statuses = [
            "Anomaly Detected",
            "Anomaly Detected",
            "Anomaly Detected"
        ]
        self.assertEqual(
            detect_persistent_warning(statuses),
            "Persistent Warning"
        )

    def test_normal_reading_resets_counter(self):
        statuses = [
            "Anomaly Detected",
            "Anomaly Detected",
            "Normal Behaviour",
            "Anomaly Detected"
        ]
        self.assertEqual(
            detect_persistent_warning(statuses),
            "No Persistent Warning"
        )

    def test_warning_remains_recorded_after_later_normal_reading(self):
        statuses = [
            "Anomaly Detected",
            "Anomaly Detected",
            "Anomaly Detected",
            "Normal Behaviour"
        ]
        self.assertEqual(
            detect_persistent_warning(statuses),
            "Persistent Warning"
        )


if __name__ == "__main__":
    unittest.main()

