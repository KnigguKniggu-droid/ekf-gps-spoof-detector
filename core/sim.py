"""
Simulate a vehicle driving a path, plus the noisy sensors a real car carries:
- IMU  (accelerometer + gyro) at high rate  -> drives the EKF prediction step
- GPS  (position) at low rate, noisy        -> drives the EKF update step

State convention used everywhere: x = [px, py, v, theta]
(position east/north in metres, speed m/s, heading radians).
"""
import numpy as np

DT = 0.1  # 10 Hz IMU


def true_trajectory(duration=60.0, dt=DT):
    """Ground-truth states + the true accel/yaw-rate inputs that produced them."""
    n = int(duration / dt)
    states = np.zeros((n, 4))
    accel = np.zeros(n)
    yaw = np.zeros(n)
    px = py = v = theta = 0.0
    for k in range(n):
        t = k * dt
        a = 1.2 if t < 5 else (-0.9 if t > 45 else 0.0)      # accelerate, cruise, brake
        om = 0.15 if 10 < t < 16 else (-0.18 if 26 < t < 32 else 0.0)  # two turns
        accel[k], yaw[k] = a, om
        states[k] = [px, py, v, theta]
        px += v * np.cos(theta) * dt
        py += v * np.sin(theta) * dt
        theta += om * dt
        v = max(0.0, v + a * dt)
    return states, accel, yaw


def imu_measurements(accel, yaw, seed=1, accel_noise=0.08, gyro_noise=0.01, accel_bias=0.03):
    rng = np.random.default_rng(seed)
    a_meas = accel + accel_bias + rng.normal(0, accel_noise, accel.shape)
    w_meas = yaw + rng.normal(0, gyro_noise, yaw.shape)
    return a_meas, w_meas


def gps_measurements(states, dt=DT, gps_hz=1.0, seed=2, gps_noise=2.0):
    """Dict {k: [px,py]} of GPS fixes (every 1/gps_hz seconds), with measurement noise."""
    rng = np.random.default_rng(seed)
    step = max(1, int((1.0 / gps_hz) / dt))
    return {k: states[k, :2] + rng.normal(0, gps_noise, 2)
            for k in range(0, len(states), step)}
