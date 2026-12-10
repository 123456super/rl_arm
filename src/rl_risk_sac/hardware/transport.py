"""Lazy RTDE access. Only arm() uploads a program; imports/read() never do."""
from dataclasses import dataclass
import ipaddress
import socket
import struct
import time
import numpy as np
from .frames import finite_vector

QUERIES = ('PolyscopeVersion', 'robotmode', 'safetymode', 'running', 'programState', 'get robot model')


def dashboard(ip):
    ipaddress.IPv4Address(ip)
    with socket.create_connection((ip, 29999), timeout=3.) as sock:
        sock.settimeout(3.)
        with sock.makefile('r', encoding='utf-8', errors='replace') as stream:
            greeting = stream.readline(8192)
            if 'Universal Robots' not in greeting or 'Dashboard' not in greeting:
                raise RuntimeError('Unexpected Dashboard server')
            result = {}
            for query in QUERIES:
                sock.sendall((query+'\n').encode('ascii'))
                result[query] = stream.readline(8192).strip()
            return result


def primary_tcp(ip):
    def exact(sock, size):
        data = bytearray()
        while len(data) < size:
            chunk = sock.recv(size-len(data))
            if not chunk:
                raise ConnectionError('Primary interface disconnected')
            data.extend(chunk)
        return data
    with socket.create_connection((ip, 30001), timeout=3.) as sock:
        sock.settimeout(3.)
        until = time.monotonic()+4.
        while time.monotonic() < until:
            size = struct.unpack('!I', exact(sock, 4))[0]
            if not 5 <= size <= 100000:
                raise RuntimeError('Invalid Primary packet')
            packet = exact(sock, size-4)
            if packet[0] != 16:
                continue
            offset = 1
            while offset < len(packet):
                length, kind = struct.unpack_from('!IB', packet, offset)
                if length < 5 or offset+length > len(packet):
                    raise RuntimeError('Invalid Primary subpackage')
                if kind == 4:
                    if length < 101:
                        raise RuntimeError('Missing TCP offset')
                    values = struct.unpack_from('!12d', packet, offset+5)
                    return {'pose': list(values[:6]), 'offset': list(values[6:])}
                offset += length
    raise RuntimeError('No Primary Cartesian Info received')


@dataclass
class Feedback:
    timestamp: float
    q: np.ndarray
    qd: np.ndarray
    tcp: np.ndarray
    robot_mode: int = 7
    safety_mode: int = 1
    speed_scaling: float = 1.


class UR5Transport:
    def __init__(self, cfg, *, receive_factory=None, control_factory=None):
        self.cfg = cfg
        self.receive_factory, self.control_factory = receive_factory, control_factory
        self.receiver = self.control = None
        self.last_velocity = np.zeros(6)
        self.last_timestamp = None
        self.last_fresh = time.monotonic()
        self.last_watchdog = 0.
        self.mode = None

    def connect(self):
        status = dashboard(self.cfg.ip)
        if status['get robot model'] != 'UR5' or status['running'] != 'Program running: false':
            raise RuntimeError('Expected UR5 with no running program')
        self.tcp_info = primary_tcp(self.cfg.ip)
        if not np.allclose(self.tcp_info['offset'], 0., atol=1e-8):
            raise RuntimeError('This deployment requires the verified zero TCP offset')
        if self.receive_factory is None:
            from rtde_receive import RTDEReceiveInterface
            self.receive_factory = RTDEReceiveInterface
        self.receiver = self.receive_factory(self.cfg.ip, float(self.cfg.servo_hz))
        self.read()
        time.sleep(.15)
        feedback = self.read()
        if self.last_timestamp is None or feedback.timestamp <= 0:
            raise RuntimeError('No robot feedback')
        if np.max(np.abs(self.receiver.getTargetQd())) > np.deg2rad(.1):
            raise RuntimeError('Robot is receiving another motion target')
        return feedback

    def read(self):
        now = time.monotonic()
        r = self.receiver
        feedback = Feedback(float(r.getTimestamp()), finite_vector(r.getActualQ(), 6, 'q'),
                            finite_vector(r.getActualQd(), 6, 'qd'),
                            finite_vector(r.getActualTCPPose(), 6, 'TCP'),
                            int(r.getRobotMode()), int(r.getSafetyMode()), float(r.getSpeedScaling()))
        if not np.isfinite(feedback.timestamp):
            raise RuntimeError('Invalid controller timestamp')
        if self.last_timestamp is not None and feedback.timestamp < self.last_timestamp:
            raise RuntimeError('Controller timestamp moved backwards')
        if self.last_timestamp is None or feedback.timestamp > self.last_timestamp:
            self.last_timestamp, self.last_fresh = feedback.timestamp, now
        if now-self.last_fresh > self.cfg.safety.feedback_timeout_s:
            raise RuntimeError('Robot feedback is stale')
        if feedback.robot_mode != 7 or feedback.safety_mode != 1:
            raise RuntimeError('Robot left RUNNING / NORMAL; no automatic recovery')
        if np.max(np.abs(feedback.qd)) > np.deg2rad(self.cfg.safety.measured_speed_abort_deg_s):
            raise RuntimeError('Measured joint speed exceeded trial abort threshold')
        return feedback

    def arm(self, expected_q):
        # Caller must have obtained explicit on-site authorization. No call to
        # this method is made in preview/status/test paths.
        if self.control is not None:
            raise RuntimeError('Transport is already armed')
        if dashboard(self.cfg.ip)['running'] != 'Program running: false':
            raise RuntimeError('A program started after preparation')
        current = self.read()
        if np.max(np.abs(current.q-expected_q)) > np.deg2rad(.1):
            raise RuntimeError('Robot moved after the reviewed starting state')
        if self.control_factory is None:
            from rtde_control import RTDEControlInterface
            self.control_factory = RTDEControlInterface
        self.control = self.control_factory(self.cfg.ip, float(self.cfg.servo_hz))
        if not np.allclose(self.control.getTCPOffset(), 0., atol=1e-8):
            raise RuntimeError('TCP offset changed')
        if not self.control.setWatchdog(self.cfg.safety.watchdog_hz):
            raise RuntimeError('Unable to enable communication watchdog')
        self.last_watchdog = time.monotonic()
        if np.max(np.abs(self.read().q-expected_q)) > np.deg2rad(.1):
            raise RuntimeError('Robot moved while the control script was uploaded')

    def heartbeat(self):
        now = time.monotonic()
        if now-self.last_watchdog >= .04:
            if not self.control.kickWatchdog():
                raise RuntimeError('Controller heartbeat rejected')
            self.last_watchdog = now

    def send_velocity(self, velocity):
        velocity = finite_vector(velocity, 6, 'command velocity')
        if self.control is None:
            raise RuntimeError('Motion requires explicit arm()')
        if np.max(np.abs(velocity)) > self.cfg.neural.velocity+1e-7:
            raise RuntimeError('Outgoing speed exceeds global limit')
        if np.max(np.abs(velocity-self.last_velocity)) > self.cfg.neural.acceleration*self.cfg.dt+1e-7:
            raise RuntimeError('Outgoing acceleration exceeds global limit')
        self.heartbeat()
        self.mode = 'speed'
        if not self.control.speedJ(velocity.tolist(), self.cfg.neural.acceleration, self.cfg.dt):
            raise RuntimeError('Controller rejected speedJ')
        self.last_velocity = velocity.copy()

    def brake(self, emit=None):
        if self.control is None:
            return
        if self.mode == 'home':
            # An unfinished native home move reaches this branch on a fault.
            self.control.stopJ(self.cfg.neural.acceleration)
            self.mode = None
            return
        if self.mode != 'speed':
            return
        zero_ticks = 0
        max_ticks = int(np.ceil(self.cfg.neural.velocity/self.cfg.neural.acceleration/self.cfg.dt))+50
        for _ in range(max_ticks):
            period = self.control.initPeriod()
            feedback = self.read()
            v = np.sign(self.last_velocity)*np.maximum(0., np.abs(self.last_velocity)-self.cfg.neural.acceleration*self.cfg.dt)
            self.send_velocity(v)
            if emit:
                emit(feedback, v)
            zero_ticks = zero_ticks+1 if np.max(np.abs(v)) < 1e-8 else 0
            self.control.waitPeriod(period)
            if zero_ticks >= 40:
                break
        self.control.speedStop(self.cfg.neural.acceleration)
        self.mode = None

    def home(self, target, emit=None):
        target = finite_vector(target, 6, 'home target')
        if not self.control.isJointsWithinSafetyLimits(target.tolist()):
            raise RuntimeError('Controller rejects home target')
        self.mode = 'home'
        if not self.control.moveJ(target.tolist(), self.cfg.home.velocity, self.cfg.home.acceleration, True):
            raise RuntimeError('Controller rejected moveJ')
        began = time.monotonic()
        initial = self.read().q.copy()
        timeout = float(np.max(np.abs(initial-target))/self.cfg.home.velocity+10.)
        while True:
            period = self.control.initPeriod()
            feedback = self.read()
            self.heartbeat()
            if emit:
                emit(feedback, np.zeros(6))
            near = np.max(np.abs(feedback.q-target)) < np.deg2rad(.1)
            # Native async completion avoids waiting forever on known J6 dither.
            if time.monotonic()-began > .2 and self.control.getAsyncOperationProgress() < 0 and near:
                self.mode = None
                return feedback
            if time.monotonic()-began > timeout:
                raise TimeoutError('Home motion timeout')
            self.control.waitPeriod(period)

    def close(self):
        errors = []
        if self.control is not None:
            try:
                self.brake()
            except BaseException as exc:
                errors.append(repr(exc))
                try:
                    # Fault stop may be faster than the planned ramp; never
                    # delay a protective stop to preserve experiment limits.
                    self.control.stopJ(self.cfg.neural.acceleration)
                except BaseException as stop_error:
                    errors.append(repr(stop_error))
            finally:
                try:
                    self.control.stopScript()
                except BaseException as exc:
                    errors.append(repr(exc))
                finally:
                    try:
                        self.control.disconnect()
                    except BaseException as exc:
                        errors.append(repr(exc))
                self.control = None
        if self.receiver is not None:
            try:
                self.receiver.disconnect()
            except BaseException as exc:
                errors.append(repr(exc))
            self.receiver = None
        return errors
