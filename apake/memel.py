import cv2
import mediapipe as mp

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(refine_landmarks=True)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

img_normal = cv2.imread("normal.jpg")
img_open_mouth = cv2.imread("open_mouth.jpg")

def detect_gesture(landmarks):
    upper_lip = landmarks[13].y
    lower_lip = landmarks[14].y
    mouth_open = lower_lip - upper_lip
    if mouth_open > 0.05:
        return "open_mouth"
    else:
        return "normal"

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    gesture = "normal"

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            gesture = detect_gesture(face_landmarks.landmark)
            mp_draw.draw_landmarks(frame, face_landmarks, mp_face.FACEMESH_CONTOURS)

    if gesture == "open_mouth":
        display = cv2.resize(img_open_mouth, (frame.shape[1], frame.shape[0]))
    else:
        display = cv2.resize(img_normal, (frame.shape[1], frame.shape[0]))

    blend = cv2.addWeighted(frame, 0.5, display, 0.5, 0)
    cv2.imshow("Gesture Controlled Image", blend)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
