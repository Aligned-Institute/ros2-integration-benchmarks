#!/usr/bin/env python3
"""hdc_payload_drop_detector.py

ROS 2 Node: Deterministic Causal Telemetry Monitor using 10,000-bit HDC Algebra.
Subscribes to `/joint_states` with real-time SensorData QoS (BEST_EFFORT, depth=1),
binds effort and acceleration into Track B hypervectors (Level Hypervector codebook),
maintains a rolling temporal permutation buffer, and publishes `/safety/emergency_stop`
and `/safety/threat_classification` upon confirmed payload-drop absence anomalies.

Requires ROS 2 Humble or Jazzy (`rclpy`, `sensor_msgs`, `std_msgs`).
"""

from __future__ import annotations

from typing import List

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String

from hdc_robotics.backends import create_supervisor_backend


class HDCPayloadDropDetector(Node):
    """Real-time supervisory ROS 2 node executing deterministic threat detection."""

    def __init__(self) -> None:
        super().__init__("hdc_payload_drop_detector")

        self.declare_parameter("backend", "local")  # 'local', 'cpp', 'active_inference', or 'http'
        self.declare_parameter("endpoint_url", "")
        self.declare_parameter("calibrate_url", "")
        self.declare_parameter("api_key_env", "")
        self.declare_parameter("timeout_sec", 0.25)
        self.declare_parameter("fail_closed", False)
        self.declare_parameter("target_joint_index", 1)  # Shoulder pitch joint
        self.declare_parameter("window_size", 5)
        self.declare_parameter("use_level_codebook", True)
        self.declare_parameter("anomaly_threshold", 0.32)
        self.declare_parameter("torque_min", -50.0)
        self.declare_parameter("torque_max", 50.0)
        self.declare_parameter("accel_min", -10.0)
        self.declare_parameter("accel_max", 10.0)
        self.declare_parameter("calibration_ticks", 0)  # >0 enables one-shot online calibration

        self.backend_name = str(self.get_parameter("backend").value).strip().lower()
        self.target_joint = int(self.get_parameter("target_joint_index").value)
        self.calibration_ticks = int(self.get_parameter("calibration_ticks").value)
        self._cal_efforts: List[float] = []
        self._cal_velocities: List[float] = []
        self._cal_timestamps: List[float] = []
        self._calibrated = self.calibration_ticks <= 0

        hdc_kwargs = (
            {
                "dim": 10000,
                "seed": 2026,
                "window_size": int(self.get_parameter("window_size").value),
                "anomaly_threshold": float(self.get_parameter("anomaly_threshold").value),
                "torque_min": float(self.get_parameter("torque_min").value),
                "torque_max": float(self.get_parameter("torque_max").value),
                "accel_min": float(self.get_parameter("accel_min").value),
                "accel_max": float(self.get_parameter("accel_max").value),
                "use_level_codebook": bool(self.get_parameter("use_level_codebook").value),
            }
            if self.backend_name in ("local", "cpp")
            else {}
        )

        self.supervisor = create_supervisor_backend(
            backend=self.backend_name,
            endpoint_url=str(self.get_parameter("endpoint_url").value),
            calibrate_url=str(self.get_parameter("calibrate_url").value),
            api_key_env=str(self.get_parameter("api_key_env").value),
            timeout_sec=float(self.get_parameter("timeout_sec").value),
            fail_closed=bool(self.get_parameter("fail_closed").value),
            **hdc_kwargs,
        )

        # Real-time SensorData QoS: avoid retransmission stalls on 1,000 Hz telemetry
        rt_sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        # Reliable QoS for safety-critical actuation interrupts
        safety_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.subscription = self.create_subscription(
            JointState,
            "/joint_states",
            self.telemetry_callback,
            qos_profile=rt_sensor_qos,
        )
        self.safety_pub = self.create_publisher(
            Bool, "/safety/emergency_stop", qos_profile=safety_qos
        )
        self.threat_pub = self.create_publisher(
            String, "/safety/threat_classification", qos_profile=safety_qos
        )

        self.get_logger().info(
            "10,000-bit HDC Causal Supervisor active (BEST_EFFORT depth=1). "
            "Monitoring /joint_states for absence anomalies..."
        )

    def telemetry_callback(self, msg: JointState) -> None:
        if (
            len(msg.effort) <= self.target_joint
            or len(msg.velocity) <= self.target_joint
        ):
            return

        current_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        effort = float(msg.effort[self.target_joint])
        velocity = float(msg.velocity[self.target_joint])

        # Optional one-shot online calibration phase
        if not self._calibrated:
            self._cal_efforts.append(effort)
            self._cal_velocities.append(velocity)
            self._cal_timestamps.append(current_time)
            if len(self._cal_efforts) >= self.calibration_ticks:
                self.supervisor.calibrate_nominal(
                    self._cal_efforts, self._cal_velocities, self._cal_timestamps
                )
                self._calibrated = True
                self.get_logger().info(
                    f"One-shot online calibration complete ({self.calibration_ticks} ticks; "
                    f"expected torque bin={self.supervisor.expected_torque_bin})."
                )
            return

        result = self.supervisor.step(
            effort=effort,
            velocity=velocity,
            timestamp=current_time,
        )

        if result.payload_drop:
            self.get_logger().error(
                f"[ABSENCE DETECTED] Payload Drop Confirmed! "
                f"Expected Bin: {result.expected_torque_bin} | Observed Bin: {result.torque_bin} | "
                f"Hamming Dist: {result.hamming_distance:.4f} | "
                f"Latency: {result.latency_us:.2f} us"
            )

            stop_cmd = Bool()
            stop_cmd.data = True
            self.safety_pub.publish(stop_cmd)

            threat_cmd = String()
            threat_cmd.data = (
                f"THREAT_PAYLOAD_DROP: Joint {self.target_joint} torque absence "
                f"(expected_bin={result.expected_torque_bin}, observed_bin={result.torque_bin}, "
                f"dist={result.hamming_distance:.3f}, latency={result.latency_us:.1f}us)"
            )
            self.threat_pub.publish(threat_cmd)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HDCPayloadDropDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
