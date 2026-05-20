import os 
import cv2 
import numpy as np
import mediapipe as mp
from collections import deque, Counter

# CONFIG
WINDOW_SIZE = 30
DATASET_PATH = "dataset"
NUM_LANDMARKS = 21
FEATURE_DIM = NUM_LANDMARKS * 3 # x, y, z for each landmark
LABELS = {
    "idle": 0,
    "swipe_left": 1,
    "swipe_right": 2,
    "hand_up": 3,
    "hand_down": 4   
}

SAVE_X_PATH = os.path.join(DATASET_PATH, "X.npy")
SAVE_Y_PATH = os.path.join(DATASET_PATH, "y.npy")

def open_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Loi khong the mo webcam")
        return None 
    return cap
def creat_mediapipe_hands():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_precision_confidence=0.5,
        min_tracking_confidence=0.5)    
    return mp_hands, hands
def normalize_landmarks(hand_landmarks):
    wrist = hand_landmarks.landmark[0]
    wrist_x , wrist_y , wrist_z = wrist.x, wrist.y, wrist.z
    
    feature = []
    for lm in hand_landmarks.Landmark:
        x = lm.x - wrist_x
        y = lm.y - wrist_y
        z = lm.z - wrist_z
        feature.extend([x, y, z])
    return feature

def save_data(X, y):
    os.makedirs(DATASET_PATH, exist_ok=True)
    
    X_np = np.array(X, dtype=np.float32)
    y_np = np.array(y, dtype=np.int64)
    
    np.save(SAVE_X_PATH, X_np)
    np.save(SAVE_Y_PATH, y_np)
    
    print(f"Da luu du lieu vao {DATASET_PATH}")
    print(f"X shape: {X_np.shape}, y shape: {y_np.shape}")
    
def main():
    cap =  open_webcam()
    if cap is None:
        return
    mp_hands, hands = creat_mediapipe_hands()
    mp_draw = mp.solutions.drawing_utils
    
    buffer = deque(maxlen=WINDOW_SIZE)
    X, y = [], []
    
    print("Bat dau thu thap du lieu. Nhan 'q' de thoat.")
    while True: 
        ret, frame = cap.read()
        if not ret:
            print("Loi khong the doc duoc frame")
            break
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        hands_detected = False
        if results.multi_hand_landmarks:
            hands_detected = True
            
            for hand_lanmarks in results.multi_hand_landmarks:
                
                mp_draw.draw_landmarks(
                    frame, 
                    hand_lanmarks, 
                    mp_hands.HAND_CONNECTIONS)
                feature_vector = normalize_landmarks(hand_lanmarks)
                
                if feature_vector.shape[0] == FEATURE_DIM:
                    buffer.append(feature_vector)
        
        cv2.putText(
            frame,
            f"Sample: {len(y)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if hands_detected else (0, 0, 255), 
            2
        )
        cv2.imshow("Data Collection", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key in [ord('0'), ord('1'), ord('2'), ord('3'), ord('4')]:
            label = LABELS[[k for k, v in LABELS.items() if v == key - ord('0')][0]]
            if len(buffer) == WINDOW_SIZE:
                sample = np.array(buffer, dtype=np.float32)
                X.append(sample)
                y.append(label)
                print(f"Da thu thap mau: {label}, Tong so mau: {len(y)}")
            else:
                print(f"Buffer chua day, dang thu thap du lieu... ({len(buffer)}/{WINDOW_SIZE})")
        elif key == ord('s'):
            save_data(X, y)
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    
    if len(y) > 0:
        save_data(X, y)
    
if __name__ == "__main__":
    main()