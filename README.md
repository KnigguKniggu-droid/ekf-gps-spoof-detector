# EKF GPS-Spoofing Detector

> **TL;DR** — An Extended Kalman Filter fusing GPS + IMU that detects GPS spoofing via a
> chi-square (NIS) test + CUSUM change detector. Clean tracking at **1.56 m RMSE, 0 false
> alarms**; catches jump and replay instantly and slow drift via CUSUM.

### Quickstart
```bash
pip install -r requirements.txt
python cli.py demo          # all spoofing scenarios (none/jump/replay/drift) + metrics
```

Fuses **GPS + IMU** with an **Extended Kalman Filter** for vehicle localization, and detects
**GPS spoofing** attacks by running a statistical consistency test on the filter's innovations.
The navigation/sensing layer of an autonomous-vehicle security stack — where attacks target
*where the car thinks it is*.

Pure Python (numpy). Core ECE: estimation theory, Kalman filtering, chi-square / CUSUM
change detection.

## Why this works
The IMU (accelerometer + gyro) and GPS are **independent** sensors. The EKF predicts the
vehicle state from the IMU; honest GPS agrees with that prediction, so the **normalized
innovation squared (NIS)** stays small — under correct modeling NIS ~ chi-square(2). A
spoofed GPS disagrees with the IMU-propagated state, so the innovations blow up.

Two complementary tests run together:
- **Instantaneous** (moving-average NIS vs chi-square threshold) — catches sudden attacks.
- **CUSUM** (cumulative sum of NIS excess) — catches *slow drift* that each looks innocent
  but biases the innovations persistently. CUSUM is the classic tool for small persistent shifts.

## Attacks modeled
| Attack | What it does | Result |
|---|---|---|
| **Jump** | sudden position teleport/offset | detected **instantly** (0 s latency) |
| **Replay** | freeze/replay an old position | detected in ~2 s |
| **Drift** | slowly walk position away from truth (stealthiest) | detected by CUSUM, **with latency** |

## Results (60 s drive, GPS @ 1 Hz, IMU @ 10 Hz)
```
NONE   : RMSE 1.56 m   |   false alarms 0          (clean tracking, no false positives)
JUMP   : detected t=30.0s (latency 0.0s)   30/30 post-attack fixes flagged
REPLAY : detected t=32.0s (latency 2.0s)   28/30 flagged
DRIFT  : detected via CUSUM (late)         (the stealthy case — see honest scope)
```

## Run it
```bash
pip install numpy
python cli.py demo            # all scenarios + detection metrics
python cli.py run drift       # one: none | drift | jump | replay
python tests/test_ekf.py      # tracking + detection guarantees
```

## Architecture
```
ekf-gps-spoof-detector/
├─ core/
│   ├─ sim.py       # ground-truth drive + noisy IMU & GPS sensors
│   ├─ ekf.py       # Extended Kalman Filter (IMU predict / GPS update, Jacobians, NIS)
│   ├─ attacks.py   # drift / jump / replay GPS spoofers
│   └─ detector.py  # chi-square NIS test + CUSUM change detector
├─ cli.py
└─ tests/
```

## Honest scope & roadmap
- **Slow drift is genuinely hard** and detected only with latency: a constant-velocity
  position drift is partially absorbed by the filter (it looks like real motion), so the
  innovations stay small until the discrepancy accumulates. This matches the GPS-spoofing
  literature — it's a real limitation, demonstrated, not hidden. Jump and replay are caught
  immediately.
- **Next:** add a windowed IMU dead-reckoning displacement cross-check (compare GPS vs
  pure-IMU displacement over a sliding window) to cut drift-detection latency to seconds.
- **Hardware path:** the same filter + detector run on a real **GPS module + IMU** (e.g. a
  u-blox GPS + MPU-6050 on a Raspberry Pi) — only the sensor I/O changes; the EKF and detector
  are unchanged.
