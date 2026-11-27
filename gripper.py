from collections import deque
from statistics import median


class Gripper:
    contactRise = 30  # mounted pad idles near 2 counts and a light direct press reads about 35

    def __init__(self, bus, calibration, sensor):
        self.bus, self.sensor = bus, sensor
        span = calibration.range_max - calibration.range_min
        self.opened = round(calibration.range_min + .50 * span)
        self.slowAt = round(calibration.range_min + .25 * span)
        self.closed = round(calibration.range_min + .02 * span)
        self.samples = deque(maxlen=9)
        self.partial = b""
        self.lastPoll = self.lastSample = float("-inf")
        self.limit = None
        self.active = False

    def pressure(self, now):
        if self.sensor is None:
            return None
        if now - self.lastPoll > .4:
            self.sensor.reset_input_buffer()
            self.samples.clear()
            self.partial = b""
        self.lastPoll = now
        lines = (self.partial + self.sensor.read(self.sensor.in_waiting)).split(b"\n")
        self.partial = lines.pop()[-24:]
        for line in lines:
            value = line.strip().removeprefix(b"FSR ")
            if line.startswith(b"FSR ") and value.isdigit() and len(value) <= 4 and int(value) <= 4095:
                if now - self.lastSample > .3:
                    self.samples.clear()
                self.samples.append(int(value))
                self.lastSample = now
        if len(self.samples) >= 3 and now - self.lastSample <= .25:
            return median(list(self.samples)[-3:])
        return None

    def begin(self, opening, now):
        bus = self.bus
        if not bus.read("Torque_Enable", "gripper", normalize=False):
            raise ValueError("jaw motor off")
        cap = min(150, bus.read("Torque_Limit", "gripper", normalize=False))
        bus.write("Torque_Limit", "gripper", cap, normalize=False, num_retry=2)
        if cap <= 0 or bus.read("Torque_Limit", "gripper", normalize=False) != cap:
            raise ValueError("check jaw torque")
        self.opening = opening
        self.torqueLimit = cap
        self.command = bus.read("Present_Position", "gripper", normalize=False, num_retry=2)
        self.approachGap = max(self.closed, self.command - 35)
        self.previous = self.started = self.lastProgress = now
        self.checkpoint = self.command
        self.contactSince = None
        self.peak = 0
        self.load = 0
        self.active = True

    def stop(self):
        if self.active:
            here = self.bus.read("Present_Position", "gripper", normalize=False, num_retry=2)
            self.bus.write("Goal_Position", "gripper", here, normalize=False, num_retry=2)
            self.active = False

    def step(self, now, pressure, approaching=False):
        actual = self.bus.read("Present_Position", "gripper", normalize=False, num_retry=2)
        if not self.opening:
            if pressure is None or pressure >= 4050:
                self.stop()
                return "check force pad"
            self.peak = max(self.peak, pressure)
            if pressure >= self.limit:
                if self.contactSince is None:
                    self.contactSince = self.lastSample
                if self.lastSample - self.contactSince >= .08:
                    self.active = False
                    return "gripped"
                return None
            self.contactSince = None
        goal = self.opened if self.opening else self.closed
        creeping = not self.opening and not approaching and actual <= self.slowAt + 8
        if (self.opening and actual >= goal - 8) or (not self.opening and actual <= goal + 3):
            self.stop()
            return "open" if self.opening else "no grip"
        if now - self.lastProgress >= .6:
            self.load = abs(self.bus.read("Present_Load", "gripper", normalize=False, num_retry=2))
            pushing = creeping and self.load >= self.torqueLimit
            blocked = abs(actual - self.checkpoint) < 3 and (pushing or abs(actual - self.command) >= (28 if creeping else 12))
            self.checkpoint, self.lastProgress = actual, now
            if blocked or now - self.started > 25:
                self.stop()
                if blocked and creeping and self.load >= .85 * self.torqueLimit and actual > self.closed + 30:
                    return "motor contact"
                return "jaw stopped"
        if approaching and not self.opening:
            goal = max(goal, self.approachGap)
        step = min(.1, now - self.previous) * (330 if self.opening else 36 if creeping else 220)
        self.previous = now
        lead = 26 if self.opening else 30 if creeping else 18
        if abs(actual - self.command) < lead:
            self.command += max(-step, min(step, goal - self.command))
            self.command = max(actual - lead, min(actual + lead, self.command))
            self.bus.write("Goal_Position", "gripper", round(self.command), normalize=False, num_retry=2)
        return None
