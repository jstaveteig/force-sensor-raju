"""Palm-guided pickup using the two taught arm poses and the jaw force pad."""
import hashlib
import json
import os
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import serial
from serial.tools.list_ports import comports
from gripper import Gripper
from hands import HandCommands, loadDetector, readHand

bodyNames = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
setupPath = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "RajuGripper" / "twoPoses.json"
ticksPerSecond = 80  # About seven degrees per second.
aimTicksPerSecond = 104
panRange = np.deg2rad(18)
extendRange = .028  # metres from the taught hover
retractRange = .045
awayRange = .036
rollRange = np.deg2rad(50)
upper = np.hypot(.11257, .028)
fore = np.hypot(.0052, .1349)
elbowOffset = np.arctan2(.1349, .0052) - np.arctan2(.028, .11257)
radiansPerTick = 2 * np.pi / 4095
# Outward along the table in the midrange-calibrated SO-100 shoulder plane.
outward = -np.exp(-1j * (np.pi/2 - 1.8 + 1.75 + np.arctan2(.028, .11257)))


def wristPosition(ticks, middle):
    angles = (ticks - middle) * radiansPerTick
    shoulder = angles[..., 1]
    bend = angles[..., 2] + elbowOffset
    return upper * np.exp(1j * shoulder) + fore * np.exp(1j * (shoulder + bend))


def solveWrist(reference, line, low, high):
    """Place the wrist at each planar point, preserving tool pitch and elbow branch."""
    middle = (low + high) / 2
    angles = (reference - middle) * radiansPerTick
    bend = angles[:, 2] + elbowOffset
    cosine = (abs(line)**2 - upper**2 - fore**2) / (2 * upper * fore)
    if np.any(abs(cosine) > 1.000001):
        raise ValueError("out of reach")
    elbow = np.sign(np.sin(bend)) * np.arccos(np.clip(cosine, -1, 1))
    lift = np.angle(line / (upper + fore * np.exp(1j * elbow)))
    path = reference.astype(float).copy()
    path[:, 1] += np.angle(np.exp(1j * (lift - angles[:, 1]))) / radiansPerTick
    path[:, 2] += np.angle(np.exp(1j * (elbow - bend))) / radiansPerTick
    path[:, 3] -= (path - reference)[:, 1:3].sum(axis=1)
    if np.any(path < low - .01) or np.any(path > high + .01):
        raise ValueError("joint limit")
    return path


def aimPoses(poses, offset, low, high):
    pair = np.array([poses["up"], poses["down"]], dtype=float)
    away, reach, roll = np.clip(offset, -1, 1)
    wrist = wristPosition(pair, (low + high) / 2)
    # 30.6 mm from the pan axis to the shoulder in the SO-100 model
    radius = .0306 + (wrist / outward).real
    heading = (pair[:, 0] - pair[0, 0]) * radiansPerTick
    radialShift = reach * (extendRange if reach >= 0 else retractRange)
    table = radius * np.exp(1j * heading) + radialShift + 1j * away * awayRange
    radialSign = np.where(radius < 0, -1, 1)
    turn = np.angle(radialSign * table * np.exp(-1j * heading))
    if np.any(abs(turn) > panRange):
        raise ValueError("aim limit")
    pair[:, 0] += turn / radiansPerTick
    pair[:, 4] += np.clip(roll * rollRange / radiansPerTick,
                          low[4] - pair[:, 4].min(), high[4] - pair[:, 4].max())
    line = wrist + (radialSign * abs(table) - radius) * outward
    return np.rint(solveWrist(pair, line, low, high)).astype(int)


def planMove(start, end, low, high, aiming=False):
    middle = (low + high) / 2
    bend = (np.array([start[2], end[2]]) - middle[2]) * radiansPerTick + elbowOffset
    if np.sin(bend[0]) * np.sin(bend[1]) <= 0:
        raise ValueError("reteach with elbow bent")
    line = np.linspace(*wristPosition(np.array([start, end]), middle), 101)
    path = solveWrist(np.linspace(start, end, len(line)), line, low, high)
    path[0], path[-1] = start, end
    steps = abs(np.diff(path, axis=0))
    if aiming:
        steps[:, 4] *= .5  # The wrist can turn at twice the aiming rate.
    distances = np.r_[0., np.cumsum(np.max(steps, axis=1))]
    return path, distances


def aimOffset(pose, center, middle):
    heading = (pose[0] - center[0]) * radiansPerTick
    radii = .0306 + (wristPosition(np.array([pose, center]), middle) / outward).real
    shift = radii[0] * np.exp(1j * heading) - radii[1]
    roll = (pose[4] - center[4]) * radiansPerTick / rollRange
    reach = shift.real / (extendRange if shift.real >= 0 else retractRange)
    return np.array([shift.imag / awayRange, reach, roll])


class CameraFeed:
    """Keep the controls responsive while the camera reads frames."""

    def __init__(self, index, detector):
        self.latest = (None, 0., "", None)
        self.ready = threading.Event()
        self.stopping = threading.Event()
        self.worker = threading.Thread(target=self.capture, args=(index, detector), daemon=True)
        self.worker.start()

    def capture(self, index, detector):
        camera = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        try:
            while camera.isOpened() and not self.stopping.is_set():
                ok, frame = camera.read()
                if not ok or self.stopping.is_set():
                    break
                stamp = time.monotonic()
                gesture, palm = readHand(detector, frame, stamp, self.latest[3], self.latest[2])
                self.latest = (frame, stamp, gesture, palm)
                self.ready.set()
        finally:
            camera.release()
            self.ready.set()

    def close(self):
        self.stopping.set()
        self.worker.join(timeout=1)


def holdPosition(bus, values, enable=False):
    bus.sync_write("Goal_Position", dict(zip(bodyNames, values.tolist())), normalize=False)
    for name, value in zip(bodyNames, values):
        if bus.read("Goal_Position", name, normalize=False, num_retry=2) != value:
            raise RuntimeError(f"check {name}")
    if enable:
        bus.enable_torque(bodyNames, num_retry=2)
        if not all(bus.sync_read("Torque_Enable", bodyNames, normalize=False, num_retry=2).values()):
            raise RuntimeError("support arm | check motor power")


def run(feed, arm, sensor, teach=False):
    bus = arm.bus
    calibration = arm.calibration
    identity = hashlib.sha256(json.dumps({name: asdict(value) for name, value in calibration.items()},
                                         sort_keys=True).encode()).hexdigest()
    low = np.array([calibration[name].range_min for name in bodyNames])
    high = np.array([calibration[name].range_max for name in bodyNames])
    middle = (low + high) / 2
    jaw = Gripper(bus, calibration["gripper"], sensor)
    hands = None
    offset = np.zeros(3)
    hoverBias = np.zeros(5)
    lastAimPlan = -1.
    pickup = ""
    liftStatus = "no grip"
    released = atHover = False
    poses = {}
    target = direction = None
    try:
        if setupPath.exists():
            saved = json.loads(setupPath.read_text(encoding="utf-8"))
            pair = np.asarray([saved["up"], saved["down"]], dtype=float)
        else:
            saved = json.loads(setupPath.with_name("setup.json").read_text(encoding="utf-8"))
            pair = np.asarray([saved["hover"], saved["pickup"]]) * (4095 / 360) + (low + high) / 2
        if (saved["identity"] == identity and pair.shape == (2, 5) and np.isfinite(pair).all()
                and (pair >= low).all() and (pair <= high).all()):
            poses = dict(zip(("up", "down"), np.rint(pair).astype(int)))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    tempLimits = bus.sync_read("Max_Temperature_Limit", bodyNames, normalize=False, num_retry=2)
    lastTick = lastHealth = 0

    def readPosition():
        raw = bus.sync_read("Present_Position", bodyNames, normalize=False, num_retry=2)
        values = np.array([raw[name] for name in bodyNames])
        if np.any(values < low) or np.any(values > high):
            raise RuntimeError("joint limit")
        return values

    if teach or not poses:
        input("support the arm, then press enter to loosen the joints ")
        try:
            bus.disable_torque(bodyNames, num_retry=2)
            if any(bus.sync_read("Torque_Enable", bodyNames, normalize=False, num_retry=2).values()):
                raise RuntimeError("check motor release")
            input("move to hover, then press enter ")
            up = readPosition()
            input("move to pickup, then press enter ")
            down = readPosition()
            if max(abs(down - up)) < 6:
                raise ValueError("hover and pickup are too close")
        finally:
            holdPosition(bus, readPosition(), enable=True)
        poses = {"up": up, "down": down}
        setupPath.parent.mkdir(parents=True, exist_ok=True)
        temp = setupPath.with_suffix(".tmp")
        temp.write_text(json.dumps({"identity": identity, "up": up.tolist(), "down": down.tolist()}), encoding="utf-8")
        temp.replace(setupPath)
    else:
        # Recover the aim when restarting at hover.
        goals = bus.sync_read("Goal_Position", bodyNames, normalize=False, num_retry=2)
        parked = np.array([goals[name] for name in bodyNames])
        previousAim = aimOffset(parked, poses["up"], middle)
        if np.all(abs(previousAim) <= 1.02):
            try:
                hover, _ = aimPoses(poses, previousAim, low, high)
                if max(abs(hover - parked)) <= 3 and max(abs(readPosition() - hover)) <= 45:
                    offset = np.clip(previousAim, -1, 1)
            except ValueError:
                pass

    cv2.namedWindow("raju", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("raju", 800, 600)
    print("ready", flush=True)
    try:
        while True:
            now = time.monotonic()
            pressure = jaw.pressure(now)
            frame, stamp, gesture, palm = feed.latest
            live = frame is not None and now - stamp < .5
            if frame is not None:
                view = frame.copy()
                if hands and hands.anchor is not None and palm is not None and atHover:
                    scale = np.array([view.shape[1], view.shape[0]])
                    start, end = np.rint(np.array([hands.anchor[:2], palm[:2]]) * scale).astype(int)
                    cv2.arrowedLine(view, tuple(start), tuple(end), (90, 235, 120), 2, cv2.LINE_AA, tipLength=.12)
                cv2.rectangle(view, (0, 0), (view.shape[1], 30), (24, 24, 24), -1)
                force = "-" if pressure is None else str(int(pressure))
                if jaw.limit is not None:
                    force += f"/{int(jaw.limit)}"
                cv2.putText(view, f"{gesture or 'no hand'} | force {force}", (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, .54, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("raju", view)
            key = cv2.waitKey(20) & 255
            if cv2.getWindowProperty("raju", cv2.WND_PROP_VISIBLE) < 1:
                break
            if hands is None:
                if key == ord("h") and live:
                    hands = HandCommands()
                continue
            if key == ord("h") or not live:
                hands = None
                jaw.stop()
                if target is not None:
                    if direction == "aim":
                        offset = np.clip(aimOffset(command, poses["up"], middle), -1, 1)
                    holdPosition(bus, readPosition())
                target = None
                if pickup == "lift" and liftStatus != "no grip":
                    pickup = "holding"
                elif pickup != "holding":
                    pickup = ""
                released = False
                continue
            event = hands.update(gesture, stamp, palm)
            if pickup and event:
                released = event in ("palm", "apart")
            steering = (pickup == "holding" and gesture == hands.lastCommand == "pinch") or (
                not pickup and hands.armed and gesture in ("palm", "apart"))
            if direction == "aim" and target is not None and not steering:
                offset = np.clip(aimOffset(command, poses["up"], middle), -1, 1)
                target = None
            if not atHover or pickup in ("lower", "lift"):
                hands.anchor = None
            action = None
            nextOffset = offset
            if not pickup and event == "pinch":
                if atHover:
                    action = "down"
                elif direction == "up" and target is not None:
                    pickup, released = "pending", False
            elif steering and (target is None or direction == "aim") and not jaw.active:
                if not atHover:
                    action = "up"
                elif hands.anchor is None:
                    hands.anchor, hands.origin = palm.copy(), offset.copy()
                else:
                    delta = palm - hands.anchor
                    delta[2] = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
                    deadband = np.array([.012, .012, np.deg2rad(2)])
                    delta -= np.clip(delta, -deadband, deadband)
                    # Camera faces the operator: their right is decreasing image x.
                    desired = np.clip(hands.origin + delta[[1, 0, 2]] * [-5, -5, 3 / rollRange], -1, 1)
                    if max(abs(desired - offset)) > .035 and now - lastAimPlan >= .10:
                        nextOffset = desired
                        action = "aim"
            if target is None and not jaw.active:
                if pickup == "pending":
                    action = "down" if atHover else "up"
                elif pickup == "lift":
                    action = "up"
                elif pickup == "holding" and released and gesture in ("palm", "apart") and hands.lastCommand == gesture:
                    action = "release" if atHover else "up"
            if action == "release":
                try:
                    jaw.begin(True, now)
                    pickup = ""
                    hands.anchor = None
                    direction = "release"
                except ValueError as error:
                    print(error, flush=True)
            elif action in ("up", "down", "aim") and ((target is None and not jaw.active) or action == direction == "aim"):
                retarget = target is not None and action == direction == "aim"
                if not all(bus.sync_read("Torque_Enable", bodyNames, normalize=False).values()):
                    hands, pickup = None, ""
                    print("check motor power", flush=True)
                    continue
                if action != "aim":
                    command = readPosition().astype(float)
                else:
                    lastAimPlan = now
                direction = action
                try:
                    hover, bottom = aimPoses(poses, nextOffset, low, high)
                    goal = hover
                    if direction == "down":
                        if pressure is None or pressure >= 4050:
                            raise ValueError("check force pad")
                        width = bus.read("Present_Position", "gripper", normalize=False)
                        if width < jaw.opened - 30:
                            if pickup != "pending":
                                pickup, released = "pending", False
                            if atHover:
                                jaw.begin(True, now)
                                direction = "release"
                                continue
                            direction = "up"
                    if direction == "down":
                        upWrist, downWrist = wristPosition(np.array([hover, bottom]), middle)
                        stroke = downWrist - upWrist
                        if abs(stroke) < .001:
                            raise ValueError("reteach down")
                        if ((wristPosition(command, middle) - upWrist) / stroke).real > .94:
                            raise ValueError("below pickup height")
                        taughtPath, _ = planMove(hover, bottom, low, high)
                        goal = np.rint(taughtPath[90]).astype(int)
                        idle = np.median(jaw.samples)
                        noise = np.median(np.abs(np.asarray(jaw.samples) - idle))
                        jaw.limit = int(np.ceil(idle + max(jaw.contactRise, 6 * noise)))
                        if jaw.limit >= 4050:
                            raise ValueError("check force pad")
                    path, distances = planMove(command, goal, low, high, aiming=direction == "aim")
                    if direction == "down":
                        jaw.begin(False, now)
                        if pickup != "pending":
                            released = False
                        pickup, atHover = "lower", False
                    elif direction == "up":
                        atHover = False
                    offset = nextOffset
                except ValueError as error:
                    if direction != "aim":
                        pickup = ""
                        if direction == "up":
                            hands = None
                        print(error, flush=True)
                    continue
                target = goal
                distance = 0.
                if not retarget:
                    lastTick, lastHealth = now, 0
                    checkpoint, checkpointTime = readPosition(), now
                deadline = now + distances[-1] / ticksPerSecond * 3 + 5
                settledSince, settledAt = None, command.copy()
            if target is None and not jaw.active:
                continue
            actual = readPosition()
            approaching = False
            if direction == "down":
                depth = ((wristPosition(actual, middle) - upWrist) / stroke).real
                approaching = depth < .87 and target is not None
                beyond = depth > .94
                if beyond or pressure is None:
                    jaw.stop()
                    holdPosition(bus, np.rint(command).astype(int) if beyond else actual)
                    target = None
                    pickup, hands = "", None
                    print("down limit" if beyond else "check force pad", flush=True)
                    continue
            if jaw.active:
                result = jaw.step(now, pressure, approaching)
                if result:
                    if target is not None:
                        holdPosition(bus, actual)
                    target = None
                    if pickup == "lower":
                        if result in ("gripped", "motor contact", "no grip"):
                            liftStatus = "holding" if result == "gripped" else result
                            pickup = "lift"
                        else:
                            pickup, hands = "", None
                    elif pickup == "pending" and result != "open":
                        pickup = ""
                    if direction == "down":
                        print(f"{result} | force {pressure}/{jaw.limit} | peak {jaw.peak} | load {jaw.load}", flush=True)
                    continue
                if jaw.contactSince is not None:
                    lastTick = now
                    continue
            if target is None:
                continue
            if now - lastHealth >= .5:
                temperatures = bus.sync_read("Present_Temperature", bodyNames, normalize=False, num_retry=2)
                faults = bus.sync_read("Status", bodyNames, normalize=False, num_retry=2)
                if any(faults.values()) or any(temperatures[name] >= tempLimits[name] - 5 for name in bodyNames):
                    jaw.stop()
                    holdPosition(bus, actual)
                    target = None
                    print("check motors", flush=True)
                    pickup, hands, atHover = "", None, False
                    continue
                lastHealth = now
            error = command - actual
            lag = max(abs(error))
            stalled = False
            if now - checkpointTime >= .8:
                progress = (actual - checkpoint) * np.sign(error)
                stalled = np.any((abs(error) >= 55) & (progress < 3))
                checkpoint, checkpointTime = actual.copy(), now
            if lag > 110 or stalled or now > deadline:
                jaw.stop()
                holdPosition(bus, actual)
                worst = np.argmax(abs(error))
                reason = "stall" if stalled else "lag" if lag > 110 else "timeout"
                target = None
                pickup, hands, atHover = "", None, False
                print(f"stopped | {bodyNames[worst]} {reason}", flush=True)
                continue
            dt = min(.1, max(0, now - lastTick))
            lastTick = now
            # Let a moving motor catch up before advancing the next target.
            rate = aimTicksPerSecond if direction == "aim" else ticksPerSecond
            if direction == "down":
                rate = min(rate, 18 + (distances[-1] - distance))
            distance = min(distances[-1], distance + rate * dt * np.clip((65 - lag) / 15, 0, 1))
            command = np.array([np.interp(distance, distances, axis) for axis in path.T])
            bus.sync_write("Goal_Position", dict(zip(bodyNames, np.rint(command).astype(int).tolist())), normalize=False)
            arrivalError = target - actual
            if direction == "aim":
                arrivalError = arrivalError - hoverBias
            tolerance = [12, 18, 18, 12, 12] if direction == "aim" else 45 if direction == "up" else 30
            if distance >= distances[-1] and np.all(abs(arrivalError) <= tolerance):
                if settledSince is None or max(abs(actual - settledAt)) > 4:
                    settledSince, settledAt = now, actual.copy()
                if direction == "aim" or now - settledSince >= .25:
                    target = None
                    if direction == "up":
                        atHover = True
                        hoverBias = command - actual
                        if pickup == "lift":
                            pickup = "" if liftStatus == "no grip" else "holding"
                            print(liftStatus, flush=True)
            else:
                settledSince = None
    finally:
        try:
            jaw.stop()
            if target is not None:
                holdPosition(bus, readPosition())
        finally:
            cv2.destroyAllWindows()


def main():
    from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

    with ExitStack() as links:
        devices = [device for device in comports() if device.vid == 0x1A86]
        if len(devices) != 1:
            raise RuntimeError("connect waveshare usb")
        arm = SO100Follower(SO100FollowerConfig(port=devices[0].device, id="raju_follower", use_degrees=True))
        arm.bus.connect()
        links.callback(arm.bus.disconnect, False)
        if not arm.is_calibrated or any(arm.bus.sync_read("Operating_Mode", normalize=False).values()):
            raise RuntimeError("check joint calibration")
        sensor = None
        ports = [d.device for d in comports() if (d.vid, d.pid) == (0x10C4, 0xEA60)]
        if len(ports) == 1:
            sensor = serial.Serial(baudrate=115200, timeout=0)
            sensor.port = ports[0]
            sensor.dtr = sensor.rts = False
            sensor.open()
            links.callback(sensor.close)
        detector = links.enter_context(loadDetector(setupPath.with_name("hand_landmarker.task")))
        for index in (1, 0):
            feed = CameraFeed(index, detector)
            feed.ready.wait(timeout=6)
            if feed.latest[0] is not None:
                links.callback(feed.close)
                print(f"camera {index} | {devices[0].device}", flush=True)
                run(feed, arm, sensor, teach=sys.argv[1:] == ["teach"])
                return
            feed.close()
        raise RuntimeError("connect camera")


if __name__ == "__main__":
    main()
