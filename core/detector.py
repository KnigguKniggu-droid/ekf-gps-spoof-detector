"""
GPS spoofing detector — a chi-square consistency test on the EKF innovations.

Insight: the IMU and GPS are independent. The EKF predicts where the car is from the IMU;
honest GPS agrees with that prediction, so the normalized innovation squared (NIS) stays
small — under correct modeling NIS ~ chi-square with 2 degrees of freedom. A spoofed GPS
disagrees with the IMU-propagated state, so NIS blows up. We watch a short moving average
of NIS to reject single-sample noise while still catching slow drift attacks.

chi-square(2) thresholds:  95% -> 5.99,  99% -> 9.21,  99.9% -> 13.8

Two complementary tests run together:
- INSTANTANEOUS: a moving average of NIS vs the chi-square(2) threshold — catches sudden
  attacks (jump, replay) immediately.
- CUSUM: a cumulative-sum test that accumulates (NIS - k) and trips at h. NIS only has to be
  *slightly* elevated for the sum to grow, so this catches slow DRIFT attacks that each look
  innocent but bias the innovations persistently. CUSUM is the classic change-detection tool
  for exactly this "small persistent shift" regime.
"""
from collections import deque

CHI2_2DOF = {"95": 5.99, "99": 9.21, "999": 13.8}


class SpoofDetector:
    def __init__(self, window=5, threshold=CHI2_2DOF["99"], cusum_k=3.0, cusum_h=14.0):
        self.threshold = threshold
        self.buf = deque(maxlen=window)
        self.cusum_k = cusum_k       # reference: honest NIS averages ~2 (the 2 dof)
        self.cusum_h = cusum_h       # alarm threshold on the accumulated excess
        self.cusum = 0.0

    def update(self, nis):
        """Feed one GPS-update NIS. Returns (is_spoof, info)."""
        self.buf.append(nis)
        avg = sum(self.buf) / len(self.buf)
        self.cusum = max(0.0, self.cusum + (nis - self.cusum_k))
        spoof = (avg > self.threshold) or (self.cusum > self.cusum_h)
        return spoof, {"nis_avg": round(avg, 2), "cusum": round(self.cusum, 1)}
