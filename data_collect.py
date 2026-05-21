import numpy as np
import os
import cv2 
import mediapipe as mp
import time
from collections import deque, Counter
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# CONFIG
WINDOW_SIZE = 30
DATASET_PATH = "dataset"
NUM_LANDMARKS = 21
FEATURE_DIM = NUM_LANDMARKS * 3 * 3
GESTURE_MODEL_PATH = "models/gesture_recognizer.task"
MAX_CAMERA_INDEX = 20
CAMERA_WARMUP_FRAMES = 60
CAMERA_BACKENDS = [
    ("DSHOW", cv2.CAP_DSHOW),
    ("MSMF", cv2.CAP_MSMF),
    ("DEFAULT", cv2.CAP_ANY),
]

LABELS = {
    "idle": 0,
    "swipe_left": 1,
    "swipe_right": 2,
    "hand_up": 3,
    "hand_down": 4
}
ID_TO_LABEL = {v: k for k, v in LABELS.items()}
SAVE_X_PATH = os.path.join(DATASET_PATH, "X.npy")
SAVE_Y_PATH = os.path.join(DATASET_PATH, "y.npy")


def scan_cameras(max_index=MAX_CAMERA_INDEX):
    available_cameras = []
    print("Dang quet camera...")

    for index in range(max_index + 1):
        for backend_name, backend in CAMERA_BACKENDS:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue

            ret = False
            for _ in range(CAMERA_WARMUP_FRAMES):
                ret, _ = cap.read()
                if ret:
                    break
                time.sleep(0.03)

            if ret:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                available_cameras.append((index, backend_name, backend))
                print(f"[{index}] {backend_name} kha dung ({width}x{height})")
                cap.release()
                break

            print(f"[{index}] {backend_name} mo duoc nhung chua doc duoc frame")
            cap.release()

    if not available_cameras:
        print("Khong tim thay camera nao kha dung")

    return available_cameras

def choose_camera(available_cameras):
    while True:
        choices = [f"{camera[0]} ({camera[1]})" for camera in available_cameras]
        if choices:
            prompt = f"Chon camera {choices}, hoac nhap m de thu cong: "
        else:
            prompt = "Nhap m de chon camera thu cong, hoac Enter de thoat: "

        choice = input(prompt).strip().lower()
        if choice == "":
            return None

        if choice == "m":
            return choose_camera_manually()

        try:
            camera_index = int(choice)
        except ValueError:
            print("Vui long nhap so index camera")
            continue

        for camera in available_cameras:
            if camera[0] == camera_index:
                return camera

        print("Camera khong nam trong danh sach kha dung")

def choose_camera_manually():
    backend_choices = {name.lower(): (name, backend) for name, backend in CAMERA_BACKENDS}
    print("Backend co the dung: DSHOW, MSMF, DEFAULT")

    while True:
        index_text = input("Nhap index camera Camo muon thu, vi du 0 hoac 1: ").strip()
        if index_text == "":
            return None

        try:
            camera_index = int(index_text)
        except ValueError:
            print("Vui long nhap so index camera")
            continue

        backend_text = input("Nhap backend (DSHOW/MSMF/DEFAULT), Enter = DSHOW: ").strip().lower()
        if backend_text == "":
            backend_text = "dshow"

        if backend_text not in backend_choices:
            print("Backend khong hop le")
            continue

        backend_name, backend = backend_choices[backend_text]
        return camera_index, backend_name, backend

# Open webcam
def open_webcam():
    camera = choose_camera(scan_cameras())
    if camera is None:
        return None

    camera_index, backend_name, backend = camera
    cap = cv2.VideoCapture(camera_index, backend)

    if not cap.isOpened():
        print(f"Loi khong the mo camera {camera_index} ({backend_name})")
        return None

    return cap

# Create MediaPipe Hands
def patch_mediapipe_windows_free():
    if os.name != "nt":
        return

    import ctypes
    from importlib import resources
    from mediapipe.tasks.python.core import mediapipe_c_bindings

    def load_raw_library_with_ucrt_free(signatures=()):
        if mediapipe_c_bindings._shared_lib is None:
            lib_path = resources.files("mediapipe.tasks.c") / "libmediapipe.dll"
            mediapipe_c_bindings._shared_lib = ctypes.CDLL(str(lib_path))

        lib = mediapipe_c_bindings._shared_lib
        if "free" not in lib.__dict__:
            ucrt = ctypes.CDLL("ucrtbase.dll")
            free = ucrt.free
            free.argtypes = [ctypes.c_void_p]
            free.restype = None
            setattr(lib, "free", free)

        for signature in signatures:
            c_func = getattr(lib, signature.func_name)
            c_func.argtypes = signature.argtypes
            c_func.restype = signature.restype

        return lib

    mediapipe_c_bindings.load_raw_library = load_raw_library_with_ucrt_free

def create_mediapipe_hands():
    if not os.path.exists(GESTURE_MODEL_PATH):
        print(f"Khong tim thay model tai {GESTURE_MODEL_PATH}")
        return None

    patch_mediapipe_windows_free()
    base_options = python.BaseOptions(model_asset_path=GESTURE_MODEL_PATH)
    
    options = vision.GestureRecognizerOptions(
        base_options=base_options, 
        running_mode=vision.RunningMode.VIDEO,
        num_hands=3,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    hands = vision.GestureRecognizer.create_from_options(options)
    return hands

def normalize_landmarks(hand_landmarks):
    wrist = hand_landmarks[0]
    middel_mcp = hand_landmarks[9]
    wrist_x, wrist_y, wrist_z = wrist.x, wrist.y, wrist.z
    
    scale = np.sqrt(
        (middel_mcp.x - wrist_x) ** 2 + 
        (middel_mcp.y - wrist_y) ** 2 + 
        (middel_mcp.z - wrist_z) ** 2
    )
    
    if scale < 1e-6:
        scale = 1.0
    feature = []
    
    for lm in hand_landmarks:
        x = (lm.x - wrist_x) / scale
        y = (lm.y - wrist_y) / scale
        z = (lm.z - wrist_z) / scale
        feature.extend([x, y, z])
    return np.array(feature, dtype=np.float32)

def draw_landmarks(frame, hand_landmarks):
    """
    API mới không dùng mp_draw giống API cũ.
    Ta tự vẽ 21 điểm và các đường nối cơ bản.
    """

    h, w, _ = frame.shape

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17)
    ]

    points = []

    for lm in hand_landmarks:
        cx = int(lm.x * w)
        cy = int(lm.y * h)
        points.append((cx, cy))

    for start, end in connections:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)

    for point in points:
        cv2.circle(frame, point, 4, (0, 0, 255), -1)


# =========================
# 5. SAVE DATASET
# =========================

def save_data(X, y):
    os.makedirs(DATASET_PATH, exist_ok=True)

    X_np = np.array(X, dtype=np.float32)
    y_np = np.array(y, dtype=np.int64)

    np.save(SAVE_X_PATH, X_np)
    np.save(SAVE_Y_PATH, y_np)

    print("\nDa luu du lieu")
    print(f"X shape: {X_np.shape}")
    print(f"y shape: {y_np.shape}")
    print(f"Saved to: {DATASET_PATH}\n")


# =========================
# 6. MAIN LOOP
# =========================

def main():
    cap = open_webcam()

    if cap is None:
        return

    hands = create_mediapipe_hands()
    if hands is None:
        cap.release()
        cv2.destroyAllWindows()
        return

    buffer = deque(maxlen=WINDOW_SIZE)

    X = []
    y = []

    print("Bat dau thu thap du lieu")
    print("0 = idle")
    print("1 = swipe_left")
    print("2 = swipe_right")
    print("3 = hand_up")
    print("4 = hand_down")
    print("s = save")
    print("q = quit")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Loi khong the doc frame")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(time.time() * 1000)

        result = hands.recognize_for_video(
            mp_image,
            timestamp_ms
        )

        hand_detected = False

        if result.hand_landmarks:
            hand_detected = True
            print("So tay:", len(result.hand_landmarks))
            for hand in result.hand_landmarks:
                draw_landmarks(frame, hand)

            feature = []
            for hand in result.hand_landmarks:
                feature.append(normalize_landmarks(hand))

            if len(feature) == 1:
                feature.append(np.zeros(NUM_LANDMARKS * 3, dtype=np.float32))

            feature_vector = np.concatenate(feature)

            if feature_vector.shape[0] == FEATURE_DIM:
                buffer.append(feature_vector)

        cv2.putText(
            frame,
            f"Samples: {len(y)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Buffer: {len(buffer)}/{WINDOW_SIZE}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Hand: {'YES' if hand_detected else 'NO'}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if hand_detected else (0, 0, 255),
            2
        )

        cv2.imshow("GestureBeat Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key in [ord("0"), ord("1"), ord("2"), ord("3"), ord("4")]:
            label = int(chr(key))

            if len(buffer) == WINDOW_SIZE:
                sample = np.array(buffer, dtype=np.float32)

                X.append(sample)
                y.append(label)

                print(
                    f"Da thu mau: {label} - {ID_TO_LABEL[label]} | "
                    f"Tong mau: {len(y)}"
                )
            else:
                print(f"Buffer chua day: {len(buffer)}/{WINDOW_SIZE}")

        elif key == ord("s"):
            save_data(X, y)

        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    if len(y) > 0:
        save_data(X, y)


if __name__ == "__main__":
    main()
