"""Tests: the EKF tracks well on honest GPS, stays quiet, and flags every spoof type."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from core.sim import true_trajectory, imu_measurements, gps_measurements, DT
from core import attacks
from core.ekf import EKF
from core.detector import SpoofDetector


def _run(gps, start_k, states, a_meas, w_meas):
    ekf, det = EKF(DT), SpoofDetector()
    ekf.x[:2] = gps[min(gps)]
    est = np.zeros((len(states), 4))
    detected = False
    fp_before = 0
    for k in range(len(states)):
        ekf.predict(a_meas[k], w_meas[k])
        if k in gps:
            nis, _ = ekf.update_gps(gps[k])
            spoof, _ = det.update(nis)
            if spoof:
                if k < start_k:
                    fp_before += 1
                elif k >= start_k:
                    detected = True
        est[k] = ekf.x
    rmse = np.sqrt(np.mean(np.sum((est[:, :2] - states[:, :2]) ** 2, axis=1)))
    return rmse, detected, fp_before


def _setup():
    states, accel, yaw = true_trajectory(60.0)
    a_meas, w_meas = imu_measurements(accel, yaw)
    gps = gps_measurements(states)
    return states, accel, yaw, a_meas, w_meas, gps, int(len(states) * 0.5)


def test_clean_tracks_and_no_false_alarms():
    states, _, _, a_meas, w_meas, gps, sk = _setup()
    rmse, detected, fp = _run(gps, sk, states, a_meas, w_meas)
    assert rmse < 5.0, f"RMSE too high: {rmse}"
    assert not detected and fp == 0, "false spoof alarm on honest GPS"


def test_drift_detected():
    states, _, _, a_meas, w_meas, gps, sk = _setup()
    g = attacks.drift(gps, sk)
    _, detected, fp = _run(g, sk, states, a_meas, w_meas)
    assert detected and fp == 0


def test_jump_detected():
    states, _, _, a_meas, w_meas, gps, sk = _setup()
    g = attacks.jump(gps, sk)
    _, detected, _ = _run(g, sk, states, a_meas, w_meas)
    assert detected


def test_replay_detected():
    states, _, _, a_meas, w_meas, gps, sk = _setup()
    g = attacks.replay(gps, sk)
    _, detected, _ = _run(g, sk, states, a_meas, w_meas)
    assert detected


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS ", name)
    print("All tests passed.")
