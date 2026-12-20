"""Iris tracking, combined (cyclopean) gaze ray, and gaze-to-screen mapping.

Keys: q = quit
      k = start the 9-point screen calibration (look at each dot until it moves on), Esc = cancel
      g = show the screen window with the no-calibration estimate (uses the screen size below)
      c = recentre (look at the lens, then press c), 1/2 and 3/4 = head yaw / pitch compensation.
          Changing c or 1-4 invalidates a calibration, so recalibrate with k afterwards.
Needs face_landmarker.task at MODEL_PATH.
"""
import math
import socket
import time
import urllib.request
from pathlib import Path
from collections import deque

import numpy as np

# ------------------------------------------------------------------ settings
MODEL_PATH = Path("/home/div/.cache/huggingface/hub/face_landmarker.task")

CAM_INDEX = 0
# CAM_WIDTH, CAM_HEIGHT = 640, 480
CAM_WIDTH, CAM_HEIGHT = 1280, 720

HFOV_DEG = 60.0                  # webcam horizontal field of view; tune so Z matches a ruler
IRIS_DIAMETER_MM = 11.7          # human average, used as the metric ruler
EYEBALL_RADIUS_MM = 12.0         # human average (~24 mm diameter)
OUTER_EYE_CORNER_DIST_MM = 90.0  # distance between landmarks 33 and 263 (NOT the 63 mm pupil distance)
BEAM_PX = 220.0                  # drawn beam length per unit of gaze deviation (pixels)
# BLINK_THRESHOLD = 0.5            # blendshape score above which the frame is skipped

# ---- blinks. A blink is detected when the blink score is high OR rises quickly above its own baseline
# (looking down also raises the score a little, so a fixed low threshold would drop those frames).
BLINK_START = 0.5                # absolute blink score that always counts as a blink
BLINK_HARD_RISE = 0.2
BLINK_RISE = 0.15                # rise above the recent baseline that counts as a blink starting
BLINK_END_MARGIN = 0.08          # blink is over when the score is back within this of the baseline
BLINK_SOFT_MAX_S = 0.15
BLINK_MAX_S = 0.4
BLINK_HOLDOFF_S = 0.20           # frames are discarded this long after the eyelids reopen

# How much of the head's turn/tilt is used to place the eyeball centre (0 = ignore, 1 = fully).
# The head angles are noisy, so low values keep the beams from following your head.
# Live keys: 1/2 = yaw comp -/+, 3/4 = pitch comp -/+
HEAD_COMP_YAW = 0.6
HEAD_COMP_PITCH = 0.0
EYE_AVERAGING = 0.8              # 0 = independent eyes, 1 = both eyes share one averaged direction

# ---- screen mapping
# A laptop webcam sits in the same plane as the screen, so the point where your gaze ray crosses the
# camera plane IS a position on the screen, in millimetres. Measure your own screen for best results.
SCREEN_W_MM = 345.0              # visible width of the display (14 inch 16:9 is about 310)
SCREEN_H_MM = 195.0              # visible height of the display
CAM_TO_SCREEN_TOP_MM = 6.0      # distance from the webcam down to the top edge of the picture
CANVAS_W, CANVAS_H = 1280, 720   # size of the drawing canvas; coordinates are normalised 0..1 so any size works
FULLSCREEN = True                # set False and maximise the window yourself if fullscreen misbehaves

# CAL_GRID_X = (0.06, 0.28, 0.5, 0.72, 0.94) # calibration dot columns (fractions of screen width)
# CAL_GRID_Y = (0.08, 0.5, 0.92)     # calibration dot rows (fractions of the screen height)
# 20 dots (4 x 5), about 44 s
CAL_GRID_X = (0.06, 0.35, 0.65, 0.94)
CAL_GRID_Y = (0.08, 0.29, 0.50, 0.71, 0.92)
# 25 dots (5 x 5), about 55 s
# CAL_GRID_X = (0.06, 0.28, 0.50, 0.72, 0.94)
# CAL_GRID_Y = (0.08, 0.29, 0.50, 0.71, 0.92)

CAL_PASSES = 1                   # 2 = every dot twice (second pass in reverse order); slower, steadier
CAL_SETTLE_S = 0.9               # time to find the dot before samples are taken
CAL_COLLECT_S = 1.0              # time spent collecting samples per dot
CAL_MIN_SAMPLES = 12             # a dot is repeated if fewer good frames than this were seen
MAP_MODEL = "affine"             # "affine" is steady; "quadratic" fits tilt but needs very clean tracking
USE_HEAD_FEATURES = True         # Let the map take into consideration the head movement/tilt during calibration and to correct after
HEAD_MIN_MOVE_DEG = 2.0          # the head terms will be used if the head's yaw or pitch varied by this much (in degrees)
HEAD_MIN_MOVE_MM = 8.0           # this also indicates how much the head can move before head terms will be used (in mm)
MAP_RIDGE = 1e-3                 # regularisation of the gaze terms (relative to the sample count)
HEAD_RIDGE  = 0.05               # stronger regularisation of head terms so they stay small unless needed

# ---- Steadiness of the final cursor ---- 
MEDIAN_FRAMES = 5                # over this many frames removes one or two frame glitches
SCREEN_MIN_CUTOFF = 0.7          # smoothing of the final screen point (units are screen widths per second)
SCREEN_BETA = 3.0
FIX_RADIUS = 0.05                # fixation lock: this is where the cursor stays still while gaze is within (0 = off)
FIX_CONFIRM = 4                  # frames outside the radius needed before the cursor jumps
FIX_ALPHA = 0.15                 # how quickly the locked cursor drifts to the middle of the gaze or fixation

SEND_UDP = False                 # send "u,v" (0..1) to another program, for example the OpenGL app
UDP_ADDR = ("127.0.0.1", 5005)

FILTER_MIN_CUTOFF = 1.0          # landmark smoothing, Hz: lower = steadier at rest, more lag
FILTER_BETA = 0.07
GAZE_MIN_CUTOFF = 1.2            # gaze direction smoothing (unit vectors, so beta is larger)
GAZE_BETA = 1.0

# ------------------------------------------------------------------ landmarks
EYES = (
    dict(name="A", iris=468, ring=(469, 470, 471, 472), outer=33, inner=133),
    dict(name="B", iris=473, ring=(474, 475, 476, 477), outer=263, inner=362),
)
HEAD_LEFT, HEAD_RIGHT, HEAD_TOP, HEAD_CHIN = 33, 263, 10, 152


# ------------------------------------------------------------------ filtering
class OneEuro:
    """One Euro filter for numpy arrays: strong smoothing when still, low lag when moving."""

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


# ------------------------------------------------------------------ geometry
def _norm(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def focal_px(width):
    return (width / 2.0) / math.tan(math.radians(HFOV_DEG) / 2.0)


def unproject_px_to_mm(pt_px, z_mm, f, cx, cy):
    """Convert pixel (x, y) and depth z_mm into camera-space (X, Y, Z) in mm."""
    return np.array([(pt_px[0] - cx) * z_mm / f, (pt_px[1] - cy) * z_mm / f, z_mm], dtype=np.float64)


def project_mm_to_px(pt_mm, f, cx, cy):
    z = max(float(pt_mm[2]), 1e-3)
    return (cx + pt_mm[0] * f / z, cy + pt_mm[1] * f / z)


def head_pose_and_position(P, f, cx, cy):
    """Return head basis R (cols: right, down, forward-into-head), head origin (mm), head depth (mm)."""
    right = _norm(P[HEAD_RIGHT] - P[HEAD_LEFT])
    down_raw = P[HEAD_CHIN] - P[HEAD_TOP]

    # Image axes are +X right, +Y down, so right x down points away from the camera, into the head.
    forward = _norm(np.cross(right, down_raw))
    down = _norm(np.cross(forward, right))
    right = _norm(np.cross(down, forward))
    R = np.stack([right, down, forward], axis=1)

    # Depth from the distance between the outer eye corners. The full 3D distance is used so that
    # turning the head does not shrink it.
    width_px = max(float(np.linalg.norm(P[HEAD_RIGHT] - P[HEAD_LEFT])), 1.0)
    z_head_mm = f * OUTER_EYE_CORNER_DIST_MM / width_px

    anchor_px = 0.25 * (P[HEAD_LEFT, :2] + P[HEAD_RIGHT, :2] + P[HEAD_TOP, :2] + P[HEAD_CHIN, :2])
    head_pos_mm = unproject_px_to_mm(anchor_px, z_head_mm, f, cx, cy)
    return R, head_pos_mm, z_head_mm


def eye_gaze_3d(P, R, z_head_mm, eye, f, cx, cy, comp_yaw=1.0, comp_pitch=1.0):
    """Eyeball centre E and gaze direction for one eye, in camera space (mm).

    Idea: the eyeball centre sits a fixed distance behind the middle of the eye corners, along the
    head's forward axis. The iris sits on the eyeball surface. So the sideways/vertical distance from
    the iris to E (as a fraction of the eyeball radius) is the sine of the gaze angle, and the depth
    component follows from the sphere equation. The head orientation only moves E in the image; it
    does not decide where the eye looks.
    """
    ring = P[list(eye["ring"])]
    d1 = np.linalg.norm(ring[0, :2] - ring[2, :2])
    d2 = np.linalg.norm(ring[1, :2] - ring[3, :2])
    d_px = max(float(d1), float(d2))        # the larger diameter is the one not squashed by viewing angle
    if d_px < 2.0:
        return None

    z_iris_mm = f * IRIS_DIAMETER_MM / d_px
    z_plane_mm = 0.7 * z_iris_mm + 0.3 * z_head_mm   # depth of the eye-opening plane

    iris_px = P[eye["iris"], :2]
    corners_px = 0.5 * (P[eye["outer"], :2] + P[eye["inner"], :2])
    iris_mm = unproject_px_to_mm(iris_px, z_plane_mm, f, cx, cy)
    corners_mm = unproject_px_to_mm(corners_px, z_plane_mm, f, cx, cy)

    # Eyeball centre: behind the corner midpoint, along the head's forward axis. It must NOT depend
    # on the iris position, otherwise the gaze signal is cancelled.
    r = EYEBALL_RADIUS_MM
    recess_mm = math.sqrt(max(r * r - (IRIS_DIAMETER_MM / 2.0) ** 2, 1.0))
    fwd = np.array([R[0, 2] * comp_yaw, R[1, 2] * comp_pitch, R[2, 2]])
    E_mm = corners_mm + recess_mm * fwd

    # Sphere model in camera space.
    v = (iris_mm[:2] - E_mm[:2]) / r
    n = float(np.linalg.norm(v))
    if n > 0.95:
        v *= 0.95 / n
        n = 0.95
    g_raw = np.array([v[0], v[1], -math.sqrt(1.0 - n * n)])   # negative z = towards the camera

    return {
        "name": eye["name"],
        "E_mm": E_mm,
        "g_raw": g_raw,
        "iris_px": iris_px,
        "centre_px": project_mm_to_px(E_mm, f, cx, cy),
        "z_mm": z_plane_mm,
    }


def beam_end_px(centre_px, E_mm, g_cam):
    """Beam tip in pixels. The arrow shows where the eye points relative to the lens, so looking
    straight at the camera gives a dot, looking left gives an arrow to the left, and so on. It is
    drawn flat (no perspective), because perspective magnifies small angle errors near the camera."""
    lens_dir = _norm(-E_mm)
    d = g_cam - lens_dir
    return (centre_px[0] + BEAM_PX * d[0], centre_px[1] + BEAM_PX * d[1])


def cyclopean(eyes):
    """Combine both eyes into one gaze ray: origin between the eyeballs, averaged direction.

    Returns (origin_mm, direction, hit) where hit is the (x, y) point in mm where the ray crosses the
    camera plane (z = 0), or None if the ray points away from the camera.
    """
    O = np.mean([e["E_mm"] for e in eyes], axis=0)
    G = _norm(np.mean([e["g"] for e in eyes], axis=0))
    hit = None
    if G[2] < -1e-3 and O[2] > 0.0:
        t = -O[2] / G[2]
        hit = (O + t * G)[:2]
    return O, G, hit


def prior_map(hit_mm):
    """Screen position (u, v in 0..1) from the camera-plane hit point, using only the screen size.

    The preview is mirrored, so +x in the image is the user's left: u runs the opposite way.
    """
    u = 0.5 - hit_mm[0] / SCREEN_W_MM
    v = (hit_mm[1] - CAM_TO_SCREEN_TOP_MM) / SCREEN_H_MM
    return np.array([u, v])

def head_features(R, head_position_mm: list):
    """Head yaw, pitch, roll (degrees) and head position (mm). Used so the map can learn head corrections"""
    yaw = math.degrees(math.atan2(R[0, 2], R[2, 2]))
    pitch = math.degrees(math.atan2(R[1, 2], R[2, 2]))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return np.array([yaw, pitch, roll, head_position_mm[0], head_position_mm[1], head_position_mm[2]])

class BlinkGate:
    """Tells the main loop which frames to throw away because of a blink.

    A blink is short: the score shoots up, then falls back. A quick glance downward also raises the
    score, but it stays up. So a small rise is only treated as a blink for a very short time, and a
    stuck gate is impossible: whatever happens, frames are never discarded for longer than BLINK_MAX_S.
    When a rise turns out to be an eye movement, the baseline moves to the new level.
    """

    def __init__(self):
        self.closed = False
        self.hard = False
        self.t_start = 0.0
        self.until = 0.0
        self.baseline = 0.1

    def update(self, score, now):
        if self.closed:
            if score > BLINK_START and score > self.baseline + BLINK_HARD_RISE:
                self.hard = True
            age = now - self.t_start
            if score < self.baseline + BLINK_END_MARGIN:             # eyelids are back: a real blink
                self.closed = False
                self.until = now + BLINK_HOLDOFF_S
            elif (not self.hard and age > BLINK_SOFT_MAX_S) or age > BLINK_MAX_S:
                self.closed = False                                    # it was an eye movement: stop discarding
                self.baseline = score
        elif score > BLINK_START and score > self.baseline + BLINK_HARD_RISE:
            self.closed, self.hard, self.t_start = True, True, now
        elif score > self.baseline + BLINK_RISE:
            self.closed, self.hard, self.t_start = True, False, now
        elif now >= self.until:
            self.baseline += 0.05 * (score - self.baseline)
        return self.closed or now < self.until                          # True = discard this frame

class MedianBuffer:
    """Median of the last few points, applied per coordinate. Remove one or two frame flicks"""

    def __init__(self, n):
        self.buf = deque(maxlen=max(1, n))

    def push(self, p):
        self.buf.append(np.asarray(p, dtype=np.float64))
        return np.median(np.array(self.buf), axis=0)

    def clear(self):
        self.buf.clear()

class FixationFilter:
    """Holds the cursor still while you fixate, and moves it only when your gaze really jumps.

    Small wobble inside FIX_RADIUS is ignored (the locked point drifts gently to the centre of the
    wobble). A jump needs FIX_CONFIRM consecutive frames outside the radius, so one-frame glitches
    (blinks, tracking errors) never move the cursor, while real saccades follow after about 0.1 s.
    """

    def __init__(self):
        self.c = None
        self.pending = []

    @staticmethod
    def _dist(a, b):
        d = a - b
        return math.hypot(d[0], d[1] * CANVAS_H / CANVAS_W)    # same physical length on both axes

    def __call__(self, p):
        p = np.asarray(p, dtype=np.float64)
        if FIX_RADIUS <= 0.0 or self.c is None:
            self.c = p.copy()
            return self.c
        if self._dist(p, self.c) <= FIX_RADIUS:
            self.pending = []
            self.c = self.c + FIX_ALPHA * (p - self.c)
        else:
            self.pending.append(p)
            if len(self.pending) >= FIX_CONFIRM:
                self.c = np.mean(self.pending, axis=0)
                self.pending = []
        return self.c

    def reset(self):
        self.c = None
        self.pending = []


# Smallest spread that is treated as real when scaling features (stops noise being amplified).
FEATURE_FLOOR = np.array([5.0, 5.0, 2.0, 2.0, 2.0, 10.0, 10.0, 20.0])

class GazeMapper:
    """Learns [hit x, hit y, head yaw, pitch, roll, head x, y, z] -> screen position (0..1).

    Uses every calibration frame (not one median per dot) and a robust fit that down-weights glitches.
    The head terms are penalised more strongly, so they only grow when the calibration really shows
    that your head position or tilt changes where the gaze lands.
    """

    def __init__(self, model="affine", use_head=True, ridge=1e-3, head_ridge=0.05):
        self.model, self.use_head = model, use_head
        self.ridge, self.head_ridge = ridge, head_ridge
        self.mu = self.sd = self.W = None

    def _design(self, F):
        Z = (np.atleast_2d(F) - self.mu) / self.sd
        Z[:, 2:] = np.clip(Z[:, 2:], -4.0, 4.0)                  # never extrapolate wildly in the head terms
        cols = [np.ones(len(Z)), Z[:, 0], Z[:, 1]]
        if self.model == "quadratic":
            cols += [Z[:, 0] * Z[:, 1], Z[:, 0] ** 2, Z[:, 1] ** 2]
        self.n_gaze_cols = len(cols)
        if self.use_head:
            cols += [Z[:, k] for k in range(2, Z.shape[1])]
        return np.column_stack(cols)

    def fit(self, F, T):
        F = np.asarray(F, dtype=np.float64)
        T = np.asarray(T, dtype=np.float64)
        self.mu = F.mean(axis=0)
        self.sd = np.maximum(F.std(axis=0), FEATURE_FLOOR[:F.shape[1]])
        A = self._design(F)
        n = len(A)
        pen = np.full(A.shape[1], self.head_ridge * n)
        pen[:self.n_gaze_cols] = self.ridge * n
        pen[0] = 0.0                                              # never shrink the offset
        P = np.diag(pen)
        self.W = np.zeros((A.shape[1], T.shape[1]))
        for k in range(T.shape[1]):                               # Huber-weighted least squares per output
            w = np.ones(n)
            for _ in range(8):
                Aw = A * w[:, None]
                beta = np.linalg.solve(A.T @ Aw + P, Aw.T @ T[:, k])
                r = T[:, k] - A @ beta
                s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-4
                w = np.minimum(1.0, 1.5 * s / np.maximum(np.abs(r), 1e-9))
            self.W[:, k] = beta

    def predict(self, F):
        out = self._design(np.asarray(F, dtype=np.float64)) @ self.W
        return out[0] if out.shape[0] == 1 else out

    def group_errors(self, F, T, groups):
        """Leave-one-dot-out check. Returns per-dot (bias, jitter), each (n_dots, 2) in screen fractions.

        bias   = how far the median prediction for a dot is from the dot (systematic error)
        jitter = how much the predictions for that dot scatter from frame to frame (noise)
        """
        F, T, groups = np.asarray(F), np.asarray(T), np.asarray(groups)
        bias, jitter = [], []
        for g in np.unique(groups):
            test = groups == g
            m = GazeMapper(self.model, self.use_head, self.ridge, self.head_ridge)
            m.fit(F[~test], T[~test])
            pred = np.atleast_2d(m.predict(F[test]))
            bias.append(np.abs(np.median(pred, axis=0) - T[test][0]))
            jitter.append(pred.std(axis=0))
        return np.array(bias), np.array(jitter)


class Calibration:
    """Shows one dot at a time and records every good frame's features while you look at it."""

    def __init__(self):
        self.base = [(u, v) for v in CAL_GRID_Y for u in CAL_GRID_X]
        self.order = []
        for p in range(max(1, CAL_PASSES)):
            idx = list(range(len(self.base)))
            if p % 2 == 1:
                idx.reverse()
            self.order += idx
        self.active = False
        self.done = False
        self.i = 0
        self.t0 = 0.0
        self.samples = []
        self.F, self.T, self.G = [], [], []

    def start(self, now):
        self.active, self.done = True, False
        self.i, self.t0 = 0, now
        self.samples = []
        self.F, self.T, self.G = [], [], []

    @property
    def total(self):
        return len(self.order)

    def update(self, now, feat):
        """Advance the state machine. Returns (target_uv or None, phase, settle progress 0..1)."""
        if not self.active:
            return None, "", 1.0
        t = now - self.t0
        target = self.base[self.order[self.i]]
        if t < CAL_SETTLE_S:
            return target, "settle", t / CAL_SETTLE_S
        if t < CAL_SETTLE_S + CAL_COLLECT_S:
            if feat is not None:
                self.samples.append(np.array(feat, dtype=np.float64))
            return target, "collect", 1.0
        if len(self.samples) >= CAL_MIN_SAMPLES:
            self.F += self.samples
            self.T += [target] * len(self.samples)
            self.G += [self.order[self.i]] * len(self.samples)
            self.i += 1
        self.samples = []
        self.t0 = now
        if self.i >= self.total:
            self.active, self.done = False, True
            return None, "", 1.0
        return self.base[self.order[self.i]], "settle", 0.0


def render_canvas(cv2, mode, target, phase, progress, uv, raw_uv, calib, info):
    """Picture shown in the 'screen' window."""
    img = np.full((CANVAS_H, CANVAS_W, 3), 20, np.uint8)
    for g in (0.25, 0.5, 0.75):
        cv2.line(img, (int(g * CANVAS_W), 0), (int(g * CANVAS_W), CANVAS_H), (40, 40, 40), 1)
        cv2.line(img, (0, int(g * CANVAS_H)), (CANVAS_W, int(g * CANVAS_H)), (40, 40, 40), 1)
    if mode == "calibrating" and target is not None:
        c = (int(target[0] * CANVAS_W), int(target[1] * CANVAS_H))
        ring = int(26 + 50 * (1.0 - progress))
        cv2.circle(img, c, ring, (255, 255, 255), 2)
        cv2.circle(img, c, 10, (0, 200, 0) if phase == "collect" else (0, 0, 255), -1)
        cv2.putText(img, f"calibration {min(calib.i + 1,calib.total)}/{calib.total}: look at the dot "
                         "and slowly move/ tilt your head a little (Esc cancels)",
                         (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)
    else:
        if raw_uv is not None:
            cv2.circle(img, (int(raw_uv[0] * CANVAS_W) , int(raw_uv[1] * CANVAS_H)), 6, (150, 150, 150), -1)
        if uv is not None:
            c = (int(uv[0] * CANVAS_W), int(uv[1] * CANVAS_H))
            cv2.circle(img, c, 16, (0, 220, 255), -1)
            cv2.circle(img, c, 24, (255, 255, 255), 2)
    if mode in ("prior", "mapped"):
        label = "calibrated" if mode == "mapped" else "no calibration (press k)"
        cv2.putText(img, f"gaze map: {label}  {info}", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)
    return img

# ------------------------------------------------------------------ main loop
def main():
    import cv2
    import mediapipe as mp

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )

    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(10):
        cap.read()

    lm_smoother = OneEuro(FILTER_MIN_CUTOFF, FILTER_BETA)
    gaze_smoothers = {e["name"]: OneEuro(GAZE_MIN_CUTOFF, GAZE_BETA) for e in EYES}
    screen_filter = OneEuro(SCREEN_MIN_CUTOFF, SCREEN_BETA)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if SEND_UDP else None
    median_buff = MedianBuffer(MEDIAN_FRAMES)
    fixation = FixationFilter()
    blink_gate = BlinkGate()

    last_ts = 0
    offsets = {}              # per-eye offset in head axes, set with 'c'
    comp_yaw, comp_pitch = HEAD_COMP_YAW, HEAD_COMP_PITCH
    last_hit = None
    last_head_pos = None
    last_state = None         # (R, per-eye results) from the latest tracked frame
    last_draw = []
    last_cyc = None           # (origin px, beam end px) of the combined beam

    calib = Calibration()
    mapper = None             # GazeMapper after a successful calibration
    mode = "idle"             # idle | prior | calibrating | mapped
    map_info = ""
    last_uv = None
    raw_uv = None
    screen_open = False

    def open_screen():
        nonlocal screen_open
        if not screen_open:
            cv2.namedWindow("screen", cv2.WINDOW_NORMAL)
            if FULLSCREEN:
                cv2.setWindowProperty("screen", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            screen_open = True

    def reset_pipeline():
        screen_filter.x_prev = None
        median_buff.clear()
        fixation.reset()

    def invalidate(reason):
        nonlocal mapper, mode, map_info
        if mapper is not None or mode == "calibrating":
            mapper, mode, map_info = None, "prior" if screen_open else "idle", reason
            reset_pipeline()

    with FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            f, cx, cy = focal_px(w), w / 2.0, h / 2.0

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            now = time.monotonic()
            ts = max(int(now * 1000), last_ts + 1)
            last_ts = ts
            result = landmarker.detect_for_video(image, ts)

            status = "no face"
            feat = None               # [hit x, hit y, head yaw, pitch, roll, x, y, z]; None on blinks / no face
            if result.face_landmarks:
                blink = 0.0
                if result.face_blendshapes:
                    scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
                    blink = max(scores.get("eyeBlinkLeft", 0.0), scores.get("eyeBlinkRight", 0.0))

                if blink_gate.update(blink, now):
                    status = "blink (holding)"       # nothing is filtered or learned from these frames
                else:
                    lm = result.face_landmarks[0]
                    P = np.array([[l.x * w, l.y * h, l.z * w] for l in lm], dtype=np.float64)
                    P = lm_smoother(P, now)

                    R, head_pos_mm, z_head_mm = head_pose_and_position(P, f, cx, cy)
                    last_head_pos = head_pos_mm

                    last_draw = []
                    eye_results = []
                    for eye in EYES:
                        res = eye_gaze_3d(P, R, z_head_mm, eye, f, cx, cy, comp_yaw, comp_pitch)
                        if res is None:
                            continue
                        # per-eye recentre offset (stored in head axes)
                        res["g"] = _norm(res["g_raw"] - R @ offsets.get(eye["name"], np.zeros(3)))
                        eye_results.append(res)

                    if eye_results:
                        # Real eyes point at the same spot, so pull the two directions together.
                        g_mean = _norm(np.mean([r_["g"] for r_ in eye_results], axis=0))
                        for res in eye_results:
                            g = _norm(EYE_AVERAGING * g_mean + (1.0 - EYE_AVERAGING) * res["g"])
                            g = _norm(gaze_smoothers[res["name"]](g, now))
                            res["g"] = g
                            last_draw.append((res["centre_px"], res["iris_px"],
                                              beam_end_px(res["centre_px"], res["E_mm"], g)))

                        last_state = (R, eye_results)
                        O, G, cyc_hit = cyclopean(eye_results)
                        mid_px = np.mean([r_["centre_px"] for r_ in eye_results], axis=0)
                        last_cyc = (mid_px, beam_end_px(mid_px, O, G))
                        if cyc_hit is not None:
                            last_hit = cyc_hit
                            feat = np.concatenate([cyc_hit, head_features(R, head_pos_mm)])
                        mean_z = float(np.mean([r_["z_mm"] for r_ in eye_results]))
                        status = f"tracking  dist ~{mean_z:.0f} mm"

            # ---------------------------------------------------------- gaze -> screen
            target, phase, progress = None, "", 1.0
            if mode == "calibrating":
                target, phase, progress = calib.update(now, feat)
                if calib.done:
                    F, T, G = np.array(calib.F), np.array(calib.T), np.array(calib.G)
                    # The head terms can only be learned if the head actually moved during calibration.
                    head_std = F[:, 2:5].std(axis=0)
                    pos_std = F[:, 5:7].std(axis=0)
                    head_moved = head_std[:2].max() >= HEAD_MIN_MOVE_DEG or pos_std.max() >= HEAD_MIN_MOVE_MM
                    use_head = USE_HEAD_FEATURES and head_moved
                    mapper = GazeMapper(MAP_MODEL, use_head, MAP_RIDGE, HEAD_RIDGE)
                    mapper.fit(F, T)
                    bias, jitter = mapper.group_errors(F, T, G)
                    spread = np.array([F[G == g, :2].mean(axis=0) for g in np.unique(G)]).std(axis=0)
                    slope = np.abs(np.array([mapper.W[1, 0], mapper.W[2, 1]]) / mapper.sd[:2])
                    gain = (1.0 / np.maximum(slope, 1e-9)) / np.array([SCREEN_W_MM, SCREEN_H_MM])
                    map_info = (f"bias ~{100 * bias[:, 0].mean():.0f}% / {100 * bias[:, 1].mean():.0f}%, "
                                f"jitter ~{100 * jitter[:, 0].mean():.0f}% / {100 * jitter[:, 1].mean():.0f}%")
                    print(f"[calibration] leave-one-dot-out, width / height: {map_info}")
                    print(f"[calibration] worst dot bias {100 * bias[:, 0].max():.0f}% / {100 * bias[:, 1].max():.0f}%")
                    print(f"[calibration] gaze spread between dots: x {spread[0]:.0f} mm, y {spread[1]:.0f} mm "
                          f"(healthy: above about 60 mm)")
                    print(f"[calibration] head movement while calibrating: yaw {head_std[0]:.1f}, "
                          f"pitch {head_std[1]:.1f}, roll {head_std[2]:.1f} deg, position {pos_std[0]:.0f} / "
                          f"{pos_std[1]:.0f} mm -> head corrections {'ON' if use_head else 'OFF'}")
                    if not use_head and USE_HEAD_FEATURES:
                        print("[calibration] tip: move and tilt your head slightly while looking at each dot, "
                              "so the map can learn to ignore head movement (press k to redo)")
                    print(f"[calibration] measured/expected gaze scale: x {abs(gain[0]):.2f}, y {abs(gain[1]):.2f} "
                          f"(1.0 = angles measured at the right scale)")
                    mode = "mapped"
                    reset_pipeline()
            elif mode in ("prior", "mapped") and feat is not None:
                raw = mapper.predict(feat) if mode == "mapped" else prior_map(feat[:2])
                med = median_buff.push(raw)
                raw_uv = np.clip(screen_filter(med, now), 0.0, 1.0)
                last_uv = fixation(raw_uv)
                if sock is not None:
                    sock.sendto(f"{last_uv[0]:.4f},{last_uv[1]:.4f}".encode(), UDP_ADDR)

            if mode != "idle":
                open_screen()
                cv2.imshow("screen", render_canvas(cv2, mode, target, phase, progress, last_uv, raw_uv,
                                                   calib, map_info))

            # ---------------------------------------------------------- preview window
            for centre, iris, end in last_draw:
                cv2.line(frame, (int(centre[0]), int(centre[1])), (int(end[0]), int(end[1])), (0, 255, 255), 1)
                cv2.circle(frame, (int(centre[0]), int(centre[1])), 4, (255, 120, 0), -1)   # eyeball centre
                cv2.circle(frame, (int(iris[0]), int(iris[1])), 3, (0, 0, 255), -1)          # iris centre
            if last_cyc is not None and last_draw:
                (mx, my), (ex, ey) = last_cyc
                cv2.line(frame, (int(mx), int(my)), (int(ex), int(ey)), (0, 255, 0), 3)       # combined beam
                cv2.circle(frame, (int(mx), int(my)), 5, (0, 255, 0), -1)

            cv2.putText(frame, f"head comp  yaw {comp_yaw:.1f} (1/2)  pitch {comp_pitch:.1f} (3/4)",
                        (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 255), 1)
            cv2.putText(frame, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if last_head_pos is not None:
                cv2.putText(frame,
                            f"head: x={last_head_pos[0]:+.0f} y={last_head_pos[1]:+.0f} z={last_head_pos[2]:.0f} mm",
                            (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 2)
            if last_hit is not None:
                cv2.putText(frame, f"gaze plane: x={last_hit[0]:+.0f} y={last_hit[1]:+.0f} mm",
                            (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            map_text = {"idle": "map: off (k = calibrate, g = estimate)",
                        "prior": "map: estimate only (k = calibrate)",
                        "calibrating": f"map: calibrating {min(calib.i + 1, calib.total)}/{calib.total}",
                        "mapped": f"map: calibrated, {map_info} (k = redo)"}[mode]
            cv2.putText(frame, map_text, (10, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 150), 2)

            cv2.imshow("gaze", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == 27 and mode == "calibrating":                   # Esc cancels a calibration
                calib.active = False
                mode = "mapped" if mapper is not None else "prior"
            if key == ord("k"):
                open_screen()
                calib.start(now)
                mode = "calibrating"
            if key == ord("g") and mode == "idle":
                mode = "prior"
                map_info = ""
            comp_changed = False
            if key == ord("1"):
                comp_yaw, comp_changed = max(0.0, comp_yaw - 0.1), True
            elif key == ord("2"):
                comp_yaw, comp_changed = min(1.0, comp_yaw + 0.1), True
            elif key == ord("3"):
                comp_pitch, comp_changed = max(0.0, comp_pitch - 0.1), True
            elif key == ord("4"):
                comp_pitch, comp_changed = min(1.0, comp_pitch + 0.1), True
            if comp_changed:
                invalidate("compensation changed, recalibrate (k)")
            if key == ord("c") and last_state is not None:
                # You are looking at the lens, so the true gaze of each eye points from E to the camera
                # (the origin). Whatever the model measured beyond that is your personal offset.
                R_c, results = last_state
                for res in results:
                    true_dir = _norm(-res["E_mm"])
                    offsets[res["name"]] = R_c.T @ (res["g_raw"] - true_dir)
                invalidate("recentred, recalibrate (k)")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()