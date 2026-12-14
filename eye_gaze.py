"""Iris tracking with head-pose/position estimation and per-eye 3D gaze beams.

Keys: q = quit, c = recentre (look straight at the camera lens, then press c),
      1/2 = head yaw compensation -/+, 3/4 = head pitch compensation -/+.
Needs face_landmarker.task at MODEL_PATH.
"""
import math
import time
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ settings
MODEL_PATH = Path("/home/div/.cache/huggingface/hub/face_landmarker.task")
CAM_INDEX = 0
CAM_WIDTH, CAM_HEIGHT = 640, 480

HFOV_DEG = 60.0                  # webcam horizontal field of view; tune so Z matches a ruler
IRIS_DIAMETER_MM = 11.7          # human average, used as the metric ruler
EYEBALL_RADIUS_MM = 12.0         # human average (~24 mm diameter)
OUTER_EYE_CORNER_DIST_MM = 90.0  # distance between landmarks 33 and 263 (NOT the 63 mm pupil distance)
BLINK_THRESHOLD = 0.5            # blendshape score above which the frame is skipped
BEAM_PX = 220.0                  # drawn beam length per unit of gaze deviation (pixels)

# How much of the head's turn/tilt is used to place the eyeball centre (0 = ignore, 1 = fully).
# The head angles are noisy, so low values keep the beams from following your head.
# Live keys: 1/2 = yaw comp -/+, 3/4 = pitch comp -/+
HEAD_COMP_YAW = 0.6
HEAD_COMP_PITCH = 0.0
EYE_AVERAGING = 0.8              # 0 = independent eyes, 1 = both eyes share one averaged direction

FILTER_MIN_CUTOFF = 1.0          # landmark smoothing, Hz: lower = steadier at rest, more lag
FILTER_BETA = 0.02
GAZE_MIN_CUTOFF = 1.2            # gaze direction smoothing (unit vectors, so beta is larger)
GAZE_BETA = 1.5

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

    # cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2) # USB Webcam
    cap = cv2.VideoCapture("http://10.131.222.108:4747/video", cv2.CAP_FFMPEG)  # DroidCam path to my phone camera
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(10):
        cap.read()

    lm_smoother = OneEuro(FILTER_MIN_CUTOFF, FILTER_BETA)
    gaze_smoothers = {e["name"]: OneEuro(GAZE_MIN_CUTOFF, GAZE_BETA) for e in EYES}

    last_ts = 0
    offsets = {}              # per-eye offset in head axes, set with 'c'
    comp_yaw, comp_pitch = HEAD_COMP_YAW, HEAD_COMP_PITCH
    last_hit = None
    last_head_pos = None
    last_state = None         # (R, per-eye results) from the latest tracked frame
    last_draw = []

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
            if result.face_landmarks:
                blink = 0.0
                if result.face_blendshapes:
                    scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
                    blink = max(scores.get("eyeBlinkLeft", 0.0), scores.get("eyeBlinkRight", 0.0))

                if blink > BLINK_THRESHOLD:
                    status = "blink (holding)"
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

                    if eye_results:
                        last_state = (R, eye_results)
                        mean_E = np.mean([r["E_mm"] for r in eye_results], axis=0)
                        mean_g = _norm(np.mean([r["g"] for r in eye_results], axis=0))
                        if mean_g[2] < -1e-3 and mean_E[2] > 0.0:
                            t = -mean_E[2] / mean_g[2]
                            last_hit = (mean_E + t * mean_g)[:2]
                        mean_z = float(np.mean([r["z_mm"] for r in eye_results]))
                        status = f"tracking  dist ~{mean_z:.0f} mm"

            for centre, iris, end in last_draw:
                cv2.line(frame, (int(centre[0]), int(centre[1])), (int(end[0]), int(end[1])), (0, 255, 255), 2)
                cv2.circle(frame, (int(centre[0]), int(centre[1])), 4, (255, 120, 0), -1)   # eyeball centre
                cv2.circle(frame, (int(iris[0]), int(iris[1])), 3, (0, 0, 255), -1)          # iris centre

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

            cv2.imshow("gaze", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("1"):
                comp_yaw = max(0.0, comp_yaw - 0.1)
            elif key == ord("2"):
                comp_yaw = min(1.0, comp_yaw + 0.1)
            elif key == ord("3"):
                comp_pitch = max(0.0, comp_pitch - 0.1)
            elif key == ord("4"):
                comp_pitch = min(1.0, comp_pitch + 0.1)
            if key == ord("c") and last_state is not None:
                # You are looking at the lens, so the true gaze of each eye points from E to the camera
                # (the origin). Whatever the model measured beyond that is your personal offset.
                R_c, results = last_state
                for res in results:
                    true_dir = _norm(-res["E_mm"])
                    offsets[res["name"]] = R_c.T @ (res["g_raw"] - true_dir)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()