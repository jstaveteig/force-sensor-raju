from hashlib import sha256
from urllib.request import urlopen

import cv2
import mediapipe as mp
import numpy as np


def loadDetector(modelPath):
    if not modelPath.exists():
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        with urlopen(url, timeout=20) as response:
            model = response.read()
        if sha256(model).hexdigest() != "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1":
            raise ValueError("hand model download failed")
        modelPath.parent.mkdir(parents=True, exist_ok=True)
        temp = modelPath.with_suffix(".tmp")
        temp.write_bytes(model)
        temp.replace(modelPath)
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(modelPath)),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=.65, min_hand_presence_confidence=.65)
    return vision.HandLandmarker.create_from_options(options)


def readHand(detector, frame, stamp, previousPalm=None, previousGesture=""):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    hands = detector.detect_for_video(image, int(stamp * 1000)).hand_landmarks
    if not hands:
        return "", None
    landmarks = np.array([[(p.x, p.y) for p in hand] for hand in hands])
    wrists = landmarks[:, 0]
    index = np.argmin(wrists[:, 1])
    if previousPalm is not None:
        gaps = np.linalg.norm(wrists - previousPalm[:2], axis=1)
        nearest = np.argmin(gaps)
        if gaps[nearest] > .20 or wrists[nearest, 1] > wrists[index, 1] + .15:
            return "", None
        index = nearest
    points = landmarks[index] * [frame.shape[1], frame.shape[0]]
    width = np.linalg.norm(points[5] - points[17])
    palmSize = max(width, np.linalg.norm(points[9] - points[0]))
    if palmSize < 22:
        return "", None
    # Wrist to knuckles gives the palm angle even when the fingertips pinch.
    dx, dy = points[[5, 9, 13, 17]].mean(axis=0) - points[0]
    if np.hypot(dx, dy) >= 16:
        tilt = np.arctan2(dx, -dy)
    elif previousPalm is not None:
        tilt = previousPalm[2]
    else:
        return "", None
    palm = np.r_[wrists[index], tilt]
    for tip in points[[4, 8]]:
        cv2.circle(frame, tuple(np.rint(tip).astype(int)), 4, (90, 235, 120), -1, cv2.LINE_AA)
    gap = np.linalg.norm(points[4] - points[8]) / palmSize
    if gap <= (.50 if previousGesture == "pinch" else .38):
        cv2.line(frame, tuple(points[4].astype(int)), tuple(points[8].astype(int)), (90, 235, 120), 2)
        return "pinch", palm
    reach = np.linalg.norm(points - points[0], axis=1)
    extended = reach[[8, 12, 16, 20]] > 1.22 * reach[[6, 10, 14, 18]]
    if gap > .64 and extended.sum() >= 3:
        return "palm", palm
    return ("apart" if gap > .64 else "hand"), palm


class HandCommands:
    def __init__(self):
        self.candidate = self.lastCommand = ""
        self.since = self.lastFrame = -1.
        self.lastSeen = -1.
        self.lastWrist = None
        self.anchor = None
        self.origin = np.zeros(3)
        self.armed = False

    def update(self, gesture, stamp, palm=None):
        if stamp <= self.lastFrame:
            return None
        switched = palm is not None and self.lastWrist is not None and np.linalg.norm(palm[:2] - self.lastWrist) > .20
        if switched or stamp - self.lastSeen > .25:
            self.candidate = self.lastCommand = ""
            self.armed = False
        self.lastFrame = stamp
        if not gesture:
            self.candidate = ""
            return None
        self.lastSeen = stamp
        self.lastWrist = None if palm is None else palm[:2]
        if gesture != self.candidate:
            self.candidate, self.since = gesture, stamp
        dwell = .18 if gesture == "pinch" else .35
        if stamp - self.since >= dwell and gesture != self.lastCommand:
            if gesture in ("palm", "apart") or (gesture == "pinch" and self.armed):
                if gesture in ("palm", "pinch"):
                    self.armed = gesture == "palm"
                self.lastCommand = gesture
                return gesture
        return None
