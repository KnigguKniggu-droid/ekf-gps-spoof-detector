"""
Extended Kalman Filter fusing IMU (prediction) + GPS (update) for vehicle localization.

Nonlinear motion model (bicycle-ish, constant within a step):
    px' = px + v*cos(theta)*dt
    py' = py + v*sin(theta)*dt
    v'  = v + a*dt           (a from accelerometer)
    th' = theta + omega*dt   (omega from gyro)

The EKF linearizes that model via the Jacobian F at each step. The GPS update returns the
**innovation** (measurement - prediction) and the **NIS** (normalized innovation squared),
which is the statistic the spoofing detector watches: under honest GPS, NIS ~ chi-square(2).
"""
import numpy as np


class EKF:
    def __init__(self, dt, gps_noise=2.0, accel_noise=0.08, gyro_noise=0.01):
        self.dt = dt
        self.x = np.zeros(4)                       # [px, py, v, theta]
        self.P = np.diag([4.0, 4.0, 1.0, 0.1])     # initial covariance
        self.R = np.eye(2) * gps_noise ** 2        # GPS measurement noise
        self.Q = np.diag([0.02, 0.02,
                          (accel_noise * dt) ** 2,
                          (gyro_noise * dt) ** 2])  # process noise
        self.H = np.array([[1.0, 0, 0, 0],
                           [0, 1.0, 0, 0]])         # GPS sees position only

    def predict(self, a, omega):
        px, py, v, th = self.x
        dt = self.dt
        self.x = np.array([px + v * np.cos(th) * dt,
                           py + v * np.sin(th) * dt,
                           max(0.0, v + a * dt),
                           th + omega * dt])
        F = np.array([
            [1, 0, np.cos(th) * dt, -v * np.sin(th) * dt],
            [0, 1, np.sin(th) * dt,  v * np.cos(th) * dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])
        self.P = F @ self.P @ F.T + self.Q

    def update_gps(self, z):
        """Fuse a GPS fix z=[px,py]. Returns (NIS, innovation)."""
        y = z - self.H @ self.x                    # innovation
        S = self.H @ self.P @ self.H.T + self.R    # innovation covariance
        S_inv = np.linalg.inv(S)
        K = self.P @ self.H.T @ S_inv              # Kalman gain
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        nis = float(y @ S_inv @ y)                 # normalized innovation squared
        return nis, y
