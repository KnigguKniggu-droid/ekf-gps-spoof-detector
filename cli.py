#!/usr/bin/env python3
"""
ekf-gps-spoof-detector — fuse GPS+IMU with an EKF and detect GPS spoofing via a
chi-square test on the filter innovations.

    python cli.py demo                 # all attack scenarios + detection metrics
    python cli.py run drift            # one: none | drift | jump | replay
"""
import argparse
import sys

import numpy as np

from core.sim import true_trajectory, imu_measurements, gps_measurements, DT
from core import attacks
from core.ekf import EKF
from core.detector import SpoofDetector

ATTACKS = {
    "none": lambda g, sk: g,
    "drift": lambda g, sk: attacks.drift(g, sk),
    "jump": lambda g, sk: attacks.jump(g, sk),
    "replay": lambda g, sk: attacks.replay(g, sk),
}


def run(attack, duration=60.0):
    states, accel, yaw = true_trajectory(duration)
    a_meas, w_meas = imu_measurements(accel, yaw)
    gps = ATTACKS[attack](gps_measurements(states), int(len(states) * 0.5))
    start_k = int(len(states) * 0.5)

    ekf, det = EKF(DT), SpoofDetector()
    ekf.x[:2] = gps[min(gps)]                      # initialize from first GPS fix
    est = np.zeros((len(states), 4))
    n_alerts = pre = post_flag = post_gps = 0
    first_alert = None

    for k in range(len(states)):
        ekf.predict(a_meas[k], w_meas[k])
        if k in gps:
            nis, _ = ekf.update_gps(gps[k])
            spoof, _ = det.update(nis)
            if spoof:
                n_alerts += 1
                if k < start_k:
                    pre += 1
                elif first_alert is None:
                    first_alert = k
            if k >= start_k:
                post_gps += 1
                post_flag += int(spoof)
        est[k] = ekf.x

    rmse = float(np.sqrt(np.mean(np.sum((est[:, :2] - states[:, :2]) ** 2, axis=1))))
    print(f"\n=== Scenario: {attack.upper()} ===")
    print(f"  EKF position RMSE         : {rmse:.2f} m")
    print(f"  GPS fixes                 : {len(gps)}")
    if attack == "none":
        print(f"  spoof alerts (false pos)  : {n_alerts}   (want ~0)")
    else:
        print(f"  attack starts at          : t={start_k*DT:.1f}s")
        if first_alert is not None:
            print(f"  DETECTED at               : t={first_alert*DT:.1f}s "
                  f"(latency {(first_alert-start_k)*DT:.1f}s)")
        else:
            print("  DETECTED                  : NO")
        print(f"  false alerts before attack: {pre}")
        print(f"  post-attack fixes flagged : {post_flag}/{post_gps}")
    return rmse


def main():
    p = argparse.ArgumentParser(description="EKF GPS-spoofing detector")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("demo")
    r = sub.add_parser("run")
    r.add_argument("attack", choices=list(ATTACKS))
    args = p.parse_args()
    if args.cmd == "run":
        run(args.attack)
    else:
        print("EKF GPS+IMU fusion — spoofing detection via chi-square innovation test")
        for atk in ATTACKS:
            run(atk)
        print("\nHonest GPS keeps NIS small; spoofed GPS disagrees with the IMU-propagated "
              "state, so NIS exceeds the chi-square(2) threshold and the attack is flagged.")


if __name__ == "__main__":
    main()
