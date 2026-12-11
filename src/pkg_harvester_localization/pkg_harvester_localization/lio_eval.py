#!/usr/bin/env python3
"""Compare Point-LIO odometry against Gazebo ground truth (sim).

Point-LIO publishes the IMU pose in its own gravity-aligned start frame
(lio_odom -> lio_body, topic /aft_mapped_to_init, stamped with lidar time).
Ground truth is the base_link pose from the gz OdometryPublisher
(/ground_truth/odom, 50 Hz). Different frames, different body points, so:
  1. the gt base pose is moved to the IMU point via the static
     base_link->imu_link TF (from robot_state_publisher), and
  2. both trajectories are re-based on an alignment pair chosen
     align_skip_s AFTER the first matched pair (skipping the filter's init
     transient -- aligning on the very first output froze its converging
     pose into the baseline and showed up as a constant offset):
         err(t) = (T_gt_a^-1 * T_gt(t))  vs  (T_lio_a^-1 * T_lio(t))

HEALTH METRICS: the summary and the periodic log include the LIO odom
receive rate (should be ~ lidar rate, 10 Hz) and the lag between the newest
ground truth and the LIO stamp. A low rate / growing lag means Point-LIO is
not keeping up (reduce points: point_filter_num / filter_size_surf).

Outputs: a log line every log_period, a CSV per run under csv_dir, a
trajectory + error plot (PNG) next to the CSV, and an RMSE / max / drift
summary on shutdown (Ctrl-C).
"""

import datetime
import math
import os
from collections import deque

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener

try:
    import matplotlib
    matplotlib.use('Agg')           # headless backend (no display on Jetson)
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


def quat_mat(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pose_mat(p, q):
    T = np.eye(4)
    T[:3, :3] = quat_mat(q.x, q.y, q.z, q.w)
    T[:3, 3] = (p.x, p.y, p.z)
    return T


def inv(T):
    R = T[:3, :3].T
    Ti = np.eye(4)
    Ti[:3, :3] = R
    Ti[:3, 3] = -R @ T[:3, 3]
    return Ti


def yaw_of(T):
    return math.atan2(T[1, 0], T[0, 0])


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class LioEval(Node):

    def __init__(self):
        super().__init__('lio_eval')
        self.declare_parameter('lio_topic', '/aft_mapped_to_init')
        self.declare_parameter('gt_topic', '/ground_truth/odom')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('imu_frame', 'imu_link')
        self.declare_parameter('csv_dir', '~/lio_eval')
        self.declare_parameter('sync_slop', 0.04)
        self.declare_parameter('align_skip_s', 5.0)
        self.declare_parameter('log_period', 5.0)

        self.base_frame = str(self.get_parameter('base_frame').value)
        self.imu_frame = str(self.get_parameter('imu_frame').value)
        self.slop = float(self.get_parameter('sync_slop').value)
        self.align_skip = float(self.get_parameter('align_skip_s').value)

        self.T_base_imu = None
        self.gt_buf = deque(maxlen=30000)        # 10 min @ 50 Hz: (t, T_gt_imu)
        self.first_match_t = None
        self.Tg0_inv = None
        self.Tl0_inv = None
        self.dist = 0.0
        self._last_xy = None
        self.n_pairs = 0
        self.n_skipped = 0
        self.sum_sq = 0.0
        self.sum_sq_xy = 0.0
        self.sum_sq_z = 0.0
        self.sum_sq_yaw = 0.0
        self.max_err = 0.0
        self.last_line = ''
        self._pairs_at_last_log = 0
        self._csv = None
        # LIO health
        self.n_lio = 0
        self.lio_t_first = None
        self.lio_t_last = None
        self.lag_sum = 0.0
        self.lag_max = 0.0

        csv_dir = os.path.expanduser(str(self.get_parameter('csv_dir').value))
        os.makedirs(csv_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        self.csv_path = os.path.join(csv_dir, f'lio_eval_{stamp}.csv')

        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self)
        self._tf_timer = self.create_timer(1.0, self._try_extrinsic)

        self.create_subscription(Odometry, str(self.get_parameter('gt_topic').value),
                                 self._on_gt, 50)
        self.create_subscription(Odometry, str(self.get_parameter('lio_topic').value),
                                 self._on_lio, 50)
        self.create_timer(float(self.get_parameter('log_period').value), self._log)
        self.get_logger().info(f'waiting for TF {self.base_frame}->{self.imu_frame} '
                               f'and odometry topics; csv -> {self.csv_path}')

    def _try_extrinsic(self):
        if self.T_base_imu is not None:
            return
        try:
            tr = self.tf_buf.lookup_transform(self.base_frame, self.imu_frame,
                                              rclpy.time.Time())
        except Exception:
            return
        t = tr.transform.translation
        q = tr.transform.rotation
        T = np.eye(4)
        T[:3, :3] = quat_mat(q.x, q.y, q.z, q.w)
        T[:3, 3] = (t.x, t.y, t.z)
        self.T_base_imu = T
        self.get_logger().info(
            f'base->imu extrinsic locked: t=({t.x:.3f},{t.y:.3f},{t.z:.3f})')
        self._tf_timer.cancel()

    @staticmethod
    def _t(stamp):
        return stamp.sec + stamp.nanosec * 1e-9

    def _on_gt(self, msg):
        if self.T_base_imu is None:
            return
        T = pose_mat(msg.pose.pose.position, msg.pose.pose.orientation) @ self.T_base_imu
        self.gt_buf.append((self._t(msg.header.stamp), T))
        if self.Tg0_inv is not None:
            xy = T[:2, 3].copy()
            if self._last_xy is not None:
                self.dist += float(np.hypot(*(xy - self._last_xy)))
            self._last_xy = xy

    def _on_lio(self, msg):
        if self.T_base_imu is None or not self.gt_buf:
            return
        t = self._t(msg.header.stamp)
        self.n_lio += 1
        if self.lio_t_first is None:
            self.lio_t_first = t
        self.lio_t_last = t
        lag = self.gt_buf[-1][0] - t
        self.lag_sum += abs(lag)
        self.lag_max = max(self.lag_max, abs(lag))

        tg, Tg = min(self.gt_buf, key=lambda p: abs(p[0] - t))
        if abs(tg - t) > self.slop:
            self.n_skipped += 1
            return
        Tl = pose_mat(msg.pose.pose.position, msg.pose.pose.orientation)
        if self.Tg0_inv is None:
            # skip the filter's init transient before freezing the alignment
            if self.first_match_t is None:
                self.first_match_t = t
                self.get_logger().info(
                    f'first matched pair; aligning after {self.align_skip:.1f} s settle')
            if t - self.first_match_t < self.align_skip:
                return
            self.Tg0_inv = inv(Tg)
            self.Tl0_inv = inv(Tl)
            self._csv = open(self.csv_path, 'w')
            self._csv.write('t,gt_x,gt_y,gt_z,gt_yaw,lio_x,lio_y,lio_z,lio_yaw,'
                            'e_xy,e_z,e_3d,e_yaw\n')
            self.get_logger().info('alignment locked, recording')
            return
        dG = self.Tg0_inv @ Tg
        dL = self.Tl0_inv @ Tl
        e = dG[:3, 3] - dL[:3, 3]
        e_xy = float(np.hypot(e[0], e[1]))
        e_z = abs(float(e[2]))
        e_3d = float(np.linalg.norm(e))
        e_yaw = wrap(yaw_of(dG) - yaw_of(dL))
        self.n_pairs += 1
        self.sum_sq += e_3d * e_3d
        self.sum_sq_xy += e_xy * e_xy
        self.sum_sq_z += e_z * e_z
        self.sum_sq_yaw += e_yaw * e_yaw
        self.max_err = max(self.max_err, e_3d)
        self._csv.write(f'{t:.3f},'
                        f'{dG[0, 3]:.4f},{dG[1, 3]:.4f},{dG[2, 3]:.4f},{yaw_of(dG):.5f},'
                        f'{dL[0, 3]:.4f},{dL[1, 3]:.4f},{dL[2, 3]:.4f},{yaw_of(dL):.5f},'
                        f'{e_xy:.4f},{e_z:.4f},{e_3d:.4f},{e_yaw:.5f}\n')
        if self.n_pairs % 50 == 0:
            self._csv.flush()
        self.last_line = (f'err {e_3d:.3f} m (xy {e_xy:.3f}, z {e_z:.3f}) '
                          f'yaw {math.degrees(e_yaw):+.2f} deg')

    def _lio_rate(self):
        if self.n_lio < 2 or self.lio_t_last is None or self.lio_t_first is None:
            return 0.0
        span = self.lio_t_last - self.lio_t_first
        return (self.n_lio - 1) / span if span > 0.1 else 0.0

    def _health(self):
        if self.n_lio == 0:
            return 'lio: NO ODOM YET'
        return (f'lio {self._lio_rate():.1f} Hz, lag avg {self.lag_sum / self.n_lio:.2f}s '
                f'max {self.lag_max:.2f}s')

    def _log(self):
        if self.n_pairs == 0:
            self.get_logger().info(
                'no aligned pairs yet '
                f'(tf {"ok" if self.T_base_imu is not None else "missing"}, '
                f'gt buffered {len(self.gt_buf)}, lio msgs {self.n_lio}, '
                f'skipped {self.n_skipped}) | {self._health()}')
            return
        rmse = math.sqrt(self.sum_sq / self.n_pairs)
        self.get_logger().info(
            f'{self.last_line} | RMSE {rmse:.3f} m | max {self.max_err:.3f} m '
            f'| dist {self.dist:.1f} m | pairs {self.n_pairs} | {self._health()}')
        if self.n_pairs == self._pairs_at_last_log:
            self.get_logger().warn(
                'no NEW pairs since last log - LIO odom stale? '
                '(point_lio "lidar loop back"? stale residual processes / '
                '/dev/shm/fastrtps_*? diverged? CPU-bound?)')
        self._pairs_at_last_log = self.n_pairs

    def finalize(self):
        if self.n_pairs == 0:
            if self._csv is not None:
                self._csv.close()
            self.get_logger().warn(f'no data recorded - nothing to summarize '
                                   f'({self._health()}, skipped {self.n_skipped})')
            return
        rmse = math.sqrt(self.sum_sq / self.n_pairs)
        rmse_xy = math.sqrt(self.sum_sq_xy / self.n_pairs)
        rmse_z = math.sqrt(self.sum_sq_z / self.n_pairs)
        rmse_yaw = math.degrees(math.sqrt(self.sum_sq_yaw / self.n_pairs))
        drift_pct = 100.0 * self.max_err / self.dist if self.dist > 1.0 else float('nan')
        lines = [
            f'pairs {self.n_pairs} (skipped {self.n_skipped})',
            f'distance travelled {self.dist:.1f} m',
            f'RMSE 3D {rmse:.3f} m (xy {rmse_xy:.3f}, z {rmse_z:.3f}) '
            f'| max {self.max_err:.3f} m ({drift_pct:.2f}% of dist)',
            f'RMSE yaw {rmse_yaw:.3f} deg',
            self._health(),
        ]
        for ln in lines:
            self._csv.write(f'# {ln}\n')
        self._csv.close()
        plot_path = self._plot()
        print('\n===== Point-LIO vs ground truth =====')
        for ln in lines:
            print('  ' + ln)
        print(f'  csv: {self.csv_path}')
        if plot_path:
            print(f'  plot: {plot_path}')
        print()

    def _plot(self):
        """Generate trajectory + error plot from CSV data."""
        if not _HAS_MPL:
            self.get_logger().warn('matplotlib not available — skipping plot')
            return None
        # Re-read the CSV we just wrote (simplest approach: data is already
        # serialised on disk, avoids threading plot state through the node).
        import csv
        rows = []
        with open(self.csv_path) as f:
            for row in csv.reader(f):
                if row[0].startswith('#') or row[0] == 't':
                    continue
                rows.append([float(x) for x in row])
        if len(rows) < 2:
            return None
        arr = np.array(rows)
        t = arr[:, 0]
        gt_x, gt_y = arr[:, 1], arr[:, 2]
        lio_x, lio_y = arr[:, 5], arr[:, 6]
        e_xy = arr[:, 9]
        e_yaw = np.degrees(arr[:, 12])

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12),
                                            gridspec_kw={'height_ratios': [3, 1, 1]})

        # --- Trajectory (top-down) ---
        ax1.plot(gt_x, gt_y, 'b-', linewidth=1.5, label='Ground truth')
        ax1.plot(lio_x, lio_y, 'r--', linewidth=1.5, label='Point-LIO')
        ax1.plot(gt_x[0], gt_y[0], 'go', markersize=8, label='Start')
        ax1.plot(gt_x[-1], gt_y[-1], 'rs', markersize=8, label='End')
        ax1.set_aspect('equal')
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_title('Trajectory: Ground truth vs Point-LIO')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)

        # --- XY error over time ---
        ax2.plot(t, e_xy, 'r-', linewidth=0.8)
        ax2.set_ylabel('XY error (m)')
        ax2.set_title('Position error over time')
        ax2.grid(True, alpha=0.3)

        # --- Yaw error over time ---
        ax3.plot(t, e_yaw, 'm-', linewidth=0.8)
        ax3.set_ylabel('Yaw error (deg)')
        ax3.set_xlabel('Time (s)')
        ax3.set_title('Yaw error over time')
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = self.csv_path.replace('.csv', '.png')
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        return plot_path


def main(args=None):
    rclpy.init(args=args)
    node = LioEval()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.finalize()
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
