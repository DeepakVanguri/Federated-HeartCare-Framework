from river.drift import ADWIN
import numpy as np

# Initialize ADWIN drift detector
drift_detector = ADWIN()

# Simulated heart rate data stream
heart_rate_stream = np.random.normal(70, 2, 100)

# Introduce concept drift (lifestyle change)
heart_rate_stream[50:] += 20

for i, rate in enumerate(heart_rate_stream):
    drift_detector.update(rate)

    if drift_detector.drift_detected:
        print(f"⚠ Concept drift detected at index {i}")
        break