from river.drift import ADWIN
import numpy as np

drift_detector = ADWIN()

heart_rate_stream = np.random.normal(70, 2, 100)
heart_rate_stream[50:] += 20  # drift

for i, val in enumerate(heart_rate_stream):
    drift_detector.update(val)

    if drift_detector.drift_detected:
        print(f"⚠ Concept drift detected at index {i}")
        break