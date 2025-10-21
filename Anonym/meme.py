import cv2
import mediapipe as mp
import numpy as np
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)

# Inisialisasi kamera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Kamera tidak terdeteksi. Pastikan webcam terhubung!")
    exit()

# Gambar reaksi
img_thinking = cv2.imread("smile.jpg")
img_smile = cv2.imread("thinking.jpg")

if img_thinking is None or img_smile is None:
    print("❌ Pastikan thinking.jpg dan smile.jpg ada di folder yang sama!")
    exit()

def detect_hand_position(hand_landmarks, width, height):
    """Klasifikasi posisi tangan untuk gesture"""
    y_positions = [lm.y * height for lm in hand_landmarks.landmark]
    avg_y = np.mean(y_positions)

    # Jika tangan lebih ke atas (area wajah)
    if avg_y < height * 0.4:
        return "thinking"
    else:
        return "smile"

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Gagal membaca frame kamera.")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    gesture = "smile"  # default gesture

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            gesture = detect_hand_position(hand_landmarks, w, h)

    # Gambar reaksi di samping kanan
    display = img_smile if gesture == "smile" else img_thinking
    display = cv2.resize(display, (w, h))

    # Gabungkan 2 tampilan secara horizontal
    combined = np.hstack((frame, display))

    cv2.putText(combined, f"Gesture: {gesture}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Hand Gesture + Reaction", combined)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC untuk keluar
        break

cap.release()
cv2.destroyAllWindows()
