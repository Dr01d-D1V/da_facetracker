import time
import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="/home/div/.cache/huggingface/hub/face_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_faces=1,
)

LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER = 468, 473

with FaceLandmarker.create_from_options(options) as landmarker:
    # cap = cv2.VideoCapture(0)

    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Show what the camera actually agreed to
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode()
    print("Camera:", cap.get(cv2.CAP_PROP_FRAME_WIDTH), "x", cap.get(cv2.CAP_PROP_FRAME_HEIGHT), fourcc)

    for _ in range(10):   # discard the first frames while the camera settles
        cap.read()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(image, int(time.monotonic() * 1000))

        if result.face_landmarks:
            lm = result.face_landmarks[0]
            for idx in (LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER):
                cv2.circle(frame, (int(lm[idx].x * w), int(lm[idx].y * h)), 3, (0, 0, 255), -1)

        cv2.imshow("iris test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()