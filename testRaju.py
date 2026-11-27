"""Exercise the normal teaching and movement controls without hardware."""
import json
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import make_dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import raju


class TwoPoseTests(unittest.TestCase):
    def testTeachRecallAndStop(self):
        calibration = make_dataclass("Calibration", ["range_min", "range_max"])
        arm = Mock()
        arm.calibration = {name: calibration(0, 4095) for name in raju.bodyNames}
        arm.calibration["gripper"] = calibration(1000, 1200)
        position = dict.fromkeys(raju.bodyNames, 2000)
        goals = position.copy()
        writes = []
        shoulderSag = 0
        registers = {"Torque_Enable": 1, "Status": 0, "Max_Temperature_Limit": 70, "Present_Temperature": 32}
        arm.bus.enable_torque.side_effect = lambda *args, **kwargs: registers.update(Torque_Enable=1)
        arm.bus.disable_torque.side_effect = lambda *args, **kwargs: registers.update(Torque_Enable=0)

        def readRegister(register, names, **settings):
            self.assertEqual(set(names), set(raju.bodyNames))
            if register == "Present_Position":
                return position.copy()
            if register == "Goal_Position":
                return goals.copy()
            return dict.fromkeys(names, registers[register])

        def writeRegister(register, values, **settings):
            self.assertEqual(register, "Goal_Position")
            self.assertEqual(set(values), set(raju.bodyNames))
            goals.update(values)
            position.update(values)
            position[raju.bodyNames[1]] += shoulderSag
            writes.append(values.copy())

        arm.bus.sync_read.side_effect = readRegister
        arm.bus.sync_write.side_effect = writeRegister
        jaw = {"Present_Position": 1040, "Torque_Enable": 1, "Torque_Limit": 150, "Present_Load": 0}
        jawWrites = []
        def writeJaw(register, name, value, **settings):
            self.assertEqual(name, "gripper")
            jaw[register] = value
            if register == "Goal_Position":
                jaw["Present_Position"] = value
                jawWrites.append((round(now*10), position[raju.bodyNames[1]], value))
        arm.bus.write.side_effect = writeJaw
        arm.bus.read.side_effect = lambda register, name, **settings: jaw[register] if name == "gripper" else goals[name]
        sensor = Mock()
        sensor.in_waiting = 6
        sensor.read.side_effect = lambda size: b"FSR 120\n" if contact else b"FSR 2\n"
        contact = False
        feed = SimpleNamespace(latest=(np.zeros((80, 400, 3), np.uint8), 0, "", None))
        now = 0.
        with tempfile.TemporaryDirectory() as folder, ExitStack() as patches:
            path = Path(folder) / "twoPoses.json"
            patches.enter_context(patch.object(raju, "setupPath", path))
            patches.enter_context(patch.object(raju.time, "monotonic", side_effect=lambda: now))
            for name in ("namedWindow", "resizeWindow", "destroyAllWindows", "imshow"):
                patches.enter_context(patch.object(cv2, name))
            endTick = 125
            patches.enter_context(patch.object(cv2, "getWindowProperty", side_effect=lambda *args: round(now * 10) <= endTick))

            def keys(delay):
                nonlocal now, contact
                tick = round(now * 10)
                now += .1
                gesture = "palm" if 6 <= tick < 66 else "pinch" if tick < 71 else "apart"
                point = np.array([.5, .5 if tick < 40 else .33, np.deg2rad(10 if tick >= 40 else 0)])
                feed.latest = (feed.latest[0], now, gesture, point)
                if tick > 50 and position[raju.bodyNames[1]] > 2030 and jaw["Present_Position"] < 1065:
                    contact = True
                return ord("h") if tick in (5, 116) else 255
            patches.enter_context(patch.object(cv2, "waitKey", side_effect=keys))
            def teach(prompt):
                if "pickup" in prompt:
                    self.assertEqual(registers["Torque_Enable"], 0)
                    position[raju.bodyNames[1]] += 90
                return ""
            with patch("builtins.input", side_effect=teach):
                raju.run(feed, arm, sensor)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["up"], [2000] * 5)
            self.assertEqual(saved["down"], [2000, 2090, 2000, 2000, 2000])
            low, high = np.zeros(5), np.full(5, 4095)
            aimedUp, _ = raju.aimPoses(saved, [.79, 0, np.deg2rad(24) / raju.rollRange], low, high)
            shoulder = [v[raju.bodyNames[1]] for v in writes]
            self.assertEqual((min(shoulder), max(shoulder)), (2000,2090))
            self.assertEqual(shoulder[-1], aimedUp[1])
            self.assertGreater(position[raju.bodyNames[0]], 2010)
            self.assertAlmostEqual((position["wrist_roll"] - 2000) * raju.radiansPerTick, np.deg2rad(24), delta=.002)
            self.assertLessEqual(max(abs(np.diff(shoulder))), 8)
            self.assertTrue(all(tick >= 66 for tick, height, value in jawWrites))
            lastGripTick = max(tick for tick,height,value in jawWrites if tick >= 66 and height > aimedUp[1])
            closing = [(tick,height,value) for tick,height,value in jawWrites if 66 <= tick <= lastGripTick]
            peak = max(range(len(closing)), key=lambda index: closing[index][2])
            self.assertTrue(1092 <= closing[peak][2] <= 1100)
            self.assertTrue(all(height == aimedUp[1] for tick,height,value in closing[:peak+1]))
            closing = closing[peak:]
            self.assertGreater(closing[-1][1], closing[0][1])
            self.assertLess(closing[-1][2], closing[0][2])
            self.assertTrue(contact and closing[-1][2] > 1024)
            reopened = [value for tick,height,value in jawWrites if tick > closing[-1][0]]
            self.assertTrue(reopened and max(reopened) >= 1092)
            self.assertTrue(all(height == aimedUp[1] for tick,height,value in jawWrites if tick > closing[-1][0]))
            frozen = path.read_bytes()
            now = 0.
            with patch("builtins.input", side_effect=["", "", KeyboardInterrupt]), self.assertRaises(KeyboardInterrupt):
                raju.run(feed, arm, sensor, teach=True)
            self.assertEqual(path.read_bytes(), frozen)
            self.assertEqual(registers["Torque_Enable"], 1)

            # Simulate the arm dipping past the endpoint during a descent.
            position.update(dict(zip(raju.bodyNames, saved["up"])))
            goals.update(position)
            jaw["Present_Position"] = 1100
            now, contact = 0., False
            writes.clear()
            jawWrites.clear()
            simulateDip, endTick = True, 92
            def dip(delay):
                nonlocal now
                tick = round(now * 10)
                now += .1
                gesture = "palm" if tick < 20 else "pinch"
                feed.latest = (feed.latest[0], now, gesture, np.array([.5, .5, 0.]))
                if simulateDip and tick == 27:
                    position[raju.bodyNames[1]] = 2095
                return ord("h") if tick == 0 else 255
            with patch.object(cv2, "waitKey", side_effect=dip):
                raju.run(feed, arm, sensor)
            self.assertTrue(jawWrites and max(tick for tick,height,value in jawWrites) <= 28)
            self.assertTrue(2000 < max(v[raju.bodyNames[1]] for v in writes) < 2082)

            # Returning to hover after an empty close must still report a miss.
            simulateDip, now = False, 0.
            position.update(zip(raju.bodyNames, saved["up"]))
            goals.update(position)
            jaw["Present_Position"] = 1100
            with patch.object(cv2, "waitKey", side_effect=dip), patch("builtins.print") as messages:
                raju.run(feed, arm, sensor)
            self.assertEqual(messages.call_args.args[0], "no grip")
            self.assertEqual([position[name] for name in raju.bodyNames], saved["up"])

            # Pause during descent, ignore the old shortcuts, then resume with a fresh palm.
            now, endTick = 0., 95
            jaw["Present_Position"] = 1100
            counts = {}
            def toggle(delay):
                tick = round(now * 10)
                key = dip(delay)
                if tick in (29, 54, 65):
                    counts[tick] = (len(writes), len(jawWrites))
                if tick >= 68:
                    feed.latest = (feed.latest[0], now, "palm", np.array([.5, .5, 0.]))
                if 34 <= tick < 41:
                    return [ord("u"), ord("d"), ord("o"), ord("t"), 32, 27, ord("q")][tick-34]
                return ord("h") if tick in (27, 55) else key
            with patch.object(cv2, "waitKey", side_effect=toggle):
                raju.run(feed, arm, sensor)
            self.assertEqual(counts[29], counts[54])
            self.assertEqual(counts[54], counts[65])
            self.assertGreater(len(writes), counts[65][0])
            self.assertEqual(len(jawWrites), counts[65][1])
            self.assertEqual(path.read_bytes(), frozen)

            # Hold the pinch through the lift and carry, then lose tracking before release.
            position.update(dict(zip(raju.bodyNames, saved["up"])))
            goals.update(position)
            jaw["Present_Position"] = 1060
            now, contact = 0., False
            endTick = 115
            jawWrites.clear()
            def carry(delay):
                nonlocal now, contact
                tick = round(now * 10)
                now += .1
                gesture = "palm" if tick < 20 else "pinch" if tick < 85 else "" if tick < 99 else "apart"
                point = np.array([.50, .50 if tick < 60 else .30, 0.])
                feed.latest = (feed.latest[0], now, gesture, point)
                if tick > 20 and position[raju.bodyNames[1]] > 2030:
                    contact = True
                return ord("h") if tick == 0 else 255
            with patch.object(cv2, "waitKey", side_effect=carry):
                raju.run(feed, arm, sensor)
            self.assertGreater(position[raju.bodyNames[0]], 2010)
            carryUp, _ = raju.aimPoses(saved, [.94, 0, 0], low, high)
            self.assertEqual(position[raju.bodyNames[1]], carryUp[1])
            gripValues = [value for tick,height,value in jawWrites if tick < 100]
            self.assertGreaterEqual(max(gripValues), 1092)
            held = gripValues[gripValues.index(max(gripValues)):]
            self.assertGreater(len(held), 2)
            self.assertTrue(np.all(np.diff(held) <= 0))
            self.assertGreater(jaw["Present_Position"], held[-1])

            # A loaded shoulder settles below its commanded hover even while tracking aim.
            shoulderSag, now, contact = 35, 0., False
            endTick = 165
            position.update(dict(zip(raju.bodyNames, saved["up"])))
            position[raju.bodyNames[1]] += shoulderSag
            goals.update(zip(raju.bodyNames, saved["up"]))
            writes.clear()
            def aim(delay):
                nonlocal now
                tick = round(now * 10)
                now += .1
                point = np.array([.5 - .15 * np.clip((tick - 85) / 18, 0, 1),
                                  .5 - .23 * np.clip((tick - 38) / 24, 0, 1),
                                  np.deg2rad(175 if tick < 38 else -140)])
                gesture = "" if 43 <= tick < 46 else "apart" if 52 <= tick < 60 else "palm"
                feed.latest = (feed.latest[0], now, gesture, point if gesture else None)
                return ord("h") if tick == 0 else 255
            with patch.object(cv2, "waitKey", side_effect=aim):
                raju.run(feed, arm, sensor)
            endpoint = np.array([goals[name] for name in raju.bodyNames])
            actualOffset = raju.aimOffset(endpoint, np.array(saved["up"]), np.full(5, 2047.5))
            np.testing.assert_allclose(actualOffset[:2], [1., .69], atol=.04)
            self.assertLessEqual(max(abs(np.diff([w[raju.bodyNames[0]] for w in writes]))), 11)
            self.assertAlmostEqual((goals["wrist_roll"] - 2000) * raju.radiansPerTick, raju.rollRange, delta=.002)
            self.assertLessEqual(max(abs(np.diff([w["wrist_roll"] for w in writes]))), 21)
            wrist = (raju.wristPosition(endpoint, np.full(5, 2047.5))
                     - raju.wristPosition(np.array(saved["up"]), np.full(5, 2047.5))) / raju.outward
            self.assertLess(abs(wrist.imag), .0005)

    def testContactNeedsFirmSustainedPressure(self):
        bus = Mock()
        bus.read.side_effect = lambda reg, *args, **kwargs: {"Torque_Enable": 1, "Torque_Limit": 150,
                                                            "Present_Position": 1100}[reg]
        jaw = raju.Gripper(bus, SimpleNamespace(range_min=1000, range_max=1200), None)
        jaw.limit = 2 + jaw.contactRise
        jaw.begin(False, 0.)
        for stamp, pressure in [(.04, 9), (.08, 35), (.12, 38), (.16, 12), (.20, 36), (.24, 39)]:
            jaw.lastSample = stamp
            self.assertIsNone(jaw.step(stamp, pressure))
        jaw.lastSample = .29
        self.assertEqual(jaw.step(.29, 37), "gripped")

    def testMotorContactDuringFinalClose(self):
        for load, position, expected in [(142, 1812, "motor contact"), (44, 1812, "jaw stopped"),
                                         (142, 1682, "no grip")]:
            bus = Mock()
            registers = {"Present_Position": position, "Torque_Enable": 1, "Torque_Limit": 150, "Present_Load": load}
            bus.read.side_effect = lambda name, *args, **settings: registers[name]
            jaw = raju.Gripper(bus, SimpleNamespace(range_min=1651, range_max=3080), None)
            jaw.limit = 32
            jaw.begin(False, 0)
            for tick in range(1, 70):
                result = jaw.step(tick * .04, 2)
                if result:
                    break
            self.assertEqual(result, expected)
            self.assertFalse(jaw.active)

    def testPinchNeedsFreshPalm(self):
        hands = raju.HandCommands()
        samples = ["pinch"] * 9 + ["palm"] * 4 + ["pinch"] * 8 + ["palm"] * 10
        samples += ["hand", "pinch", "", "", "", "pinch"] + ["pinch"] * 10 + ["palm"] * 10 + ["pinch"] * 12
        commands = []
        for index, gesture in enumerate(samples):
            stamp = index / 10
            key = hands.update(gesture, stamp)
            if key is not None:
                commands.append(key)
            self.assertIsNone(hands.update(gesture, stamp))
        self.assertEqual(commands, ["palm", "palm", "pinch"])
        self.assertIsNone(hands.update("pinch", len(samples) + 1.))

    def testPinchWithCurledFingers(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        points = np.tile([160., 140.], (21, 1))
        points[[0, 5, 9, 13, 17]] = [[160, 165], [151, 115], [157, 111], [164, 113], [170, 115]]
        points[[4, 8]] = [[151, 129], [162, 130]]
        hand = [SimpleNamespace(x=x/320, y=y/240) for x,y in points]
        detector = Mock()
        detector.detect_for_video.return_value.hand_landmarks = [hand]
        gesture, palm = raju.readHand(detector, frame, 1.)
        self.assertEqual(gesture, "pinch")
        commands = raju.HandCommands()
        for stamp in [0., .10, .20, .30, .40]:
            commands.update("palm", stamp, palm)
        commands.update("", .45)
        self.assertIsNone(commands.update(gesture, .51, palm))
        self.assertEqual(commands.update(gesture, .70, palm), "pinch")
        self.assertIsNone(commands.update(gesture, .76, palm))

    def testWristFollowsStraightLine(self):
        low, high = np.zeros(5), np.full(5, 4095)
        start, end = np.array([2100, 2000, 2000, 2150, 2100]), np.array([2100, 2450, 2120, 2010, 2110])
        path, distances = raju.planMove(start, end, low, high)
        angles = (path - (low + high) / 2) * (2*np.pi/4095)
        shoulder = angles[:, 1]
        forearm = shoulder + angles[:, 2] + np.arctan2(.1349, .0052) - np.arctan2(.028, .11257)
        wrist = np.hypot(.11257,.028)*np.exp(1j*shoulder) + np.hypot(.0052,.1349)*np.exp(1j*forearm)
        np.testing.assert_allclose(wrist, np.linspace(wrist[0], wrist[-1], len(path)), atol=1e-8)
        np.testing.assert_array_equal(path[[0,-1]], [start,end])
        self.assertTrue(np.all(np.diff(distances) > 0))


if __name__ == "__main__":
    unittest.main()
