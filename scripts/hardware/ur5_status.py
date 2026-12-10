#!/usr/bin/env python3
"""Read Dashboard and RTDE state without creating a robot control interface."""
from __future__ import annotations

import argparse
from datetime import datetime
import ipaddress
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import time


# Fixed read-only queries: never accept arbitrary Dashboard commands.
DASHBOARD_QUERIES = (
    "PolyscopeVersion", "robotmode", "safetymode", "running",
    "programState", "get loaded program", "get robot model",
)
RTDE_OUTPUTS = (
    "timestamp", "actual_q", "actual_qd", "actual_TCP_pose",
    "actual_TCP_speed", "robot_mode", "safety_mode", "speed_scaling",
)
RESULT_PREFIX = "UR5_STATUS_JSON="


def robot_address(value: str) -> str:
    address = ipaddress.IPv4Address(value)
    if address.is_unspecified or address.is_multicast or str(address) == "255.255.255.255":
        raise argparse.ArgumentTypeError("需要明确的机器人 IPv4 单播地址")
    return str(address)


def dashboard_status(ip: str, timeout: float) -> dict:
    with socket.create_connection((ip, 29999), timeout=timeout) as sock:
        sock.settimeout(timeout)
        with sock.makefile("r", encoding="utf-8", errors="replace") as stream:
            greeting = stream.readline(8192).strip()
            if "Universal Robots" not in greeting or "Dashboard" not in greeting:
                raise RuntimeError(f"Dashboard 身份未确认: {greeting!r}")
            responses = {}
            for query in DASHBOARD_QUERIES:
                sock.sendall((query + "\n").encode("ascii"))
                response = stream.readline(8192)
                if not response:
                    raise ConnectionError(f"Dashboard 在查询 {query!r} 时断开")
                responses[query] = response.strip()
    return {"greeting": greeting, "responses": responses}


def rtde_snapshot(ip: str) -> dict:
    # RTDEControlInterface uploads a control program. Deliberately do not import
    # or construct it, and never create RTDE input recipes or IO interfaces.
    import rtde_receive

    receiver = rtde_receive.RTDEReceiveInterface(ip, 125.0, list(RTDE_OUTPUTS), False)
    try:
        first_timestamp = receiver.getTimestamp()
        time.sleep(.15)
        q = receiver.getActualQ()
        result = {
            "requested_frequency_hz": 125.0,
            "controller_timestamp_s": receiver.getTimestamp(),
            "joint_positions_rad": q,
            "joint_positions_deg": [math.degrees(x) for x in q],
            "joint_velocities_rad_s": receiver.getActualQd(),
            "tcp_pose_m_rotvec_rad": receiver.getActualTCPPose(),
            "tcp_speed_m_s_rad_s": receiver.getActualTCPSpeed(),
            "robot_mode_code": receiver.getRobotMode(),
            "safety_mode_code": receiver.getSafetyMode(),
            "speed_scaling": receiver.getSpeedScaling(),
        }
        result["timestamp_advanced"] = result["controller_timestamp_s"] > first_timestamp
        return result
    finally:
        receiver.disconnect()


def bounded_rtde_snapshot(ip: str, timeout: float) -> dict:
    # Bound connection and disconnect even if the native receive API blocks.
    command = [sys.executable, str(Path(__file__).resolve()), "--ip", ip, "--rtde-worker"]
    completed = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    if completed.returncode:
        raise RuntimeError((completed.stderr or completed.stdout).strip()[-1500:])
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    raise RuntimeError("RTDE 子进程没有返回有效状态")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", type=robot_address, required=True)
    parser.add_argument("--timeout", type=float, default=10., help="RTDE 最大等待秒数")
    parser.add_argument("--dashboard-only", action="store_true")
    parser.add_argument("--output", type=Path, help="可选 JSON 记录路径")
    parser.add_argument("--rtde-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or not 0 < args.timeout <= 60:
        parser.error("timeout 必须在 0–60 秒之间")
    if args.rtde_worker:
        print(RESULT_PREFIX + json.dumps(rtde_snapshot(args.ip)), flush=True)
        return 0

    result = {
        "robot_ip": args.ip,
        "observed_at": datetime.now().astimezone().isoformat(),
        "read_only": True,
        "motion_commands_sent": False,
        "errors": {},
        "warnings": [],
    }
    try:
        result["dashboard"] = dashboard_status(args.ip, min(args.timeout, 3.))
    except (OSError, RuntimeError) as error:
        result["errors"]["dashboard"] = str(error)
    if not args.dashboard_only:
        try:
            result["rtde"] = bounded_rtde_snapshot(args.ip, args.timeout)
        except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError) as error:
            result["errors"]["rtde"] = str(error)

    responses = result.get("dashboard", {}).get("responses", {})
    if responses.get("robotmode") == "Robotmode: POWER_OFF":
        result["warnings"].append("关节电源 POWER_OFF；当前关节读数不能作为运动起点。")
    if responses.get("safetymode") not in (None, "Safetymode: NORMAL"):
        result["warnings"].append("安全模式不是 NORMAL；本程序不解锁或复位。")
    if "rtde" in result and not result["rtde"]["timestamp_advanced"]:
        result["warnings"].append("RTDE 时间戳未更新；状态可能陈旧。")
    result["warnings"].append("只读连接结果不代表现场已具备运动条件。")
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 2 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
