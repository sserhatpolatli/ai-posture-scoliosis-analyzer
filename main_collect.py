import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
pose = mp_pose.Pose()

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.degrees(np.arccos(cosine_angle))
    return angle

csv_file = "data.csv"
if not os.path.exists(csv_file):
    pd.DataFrame(columns=["neck_angle", "label"]).to_csv(csv_file, index=False)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    angle = None

    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark

        ear = lm[mp_pose.PoseLandmark.LEFT_EAR]
        shoulder = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
        hip = lm[mp_pose.PoseLandmark.LEFT_HIP]

        ear_xy = [ear.x * w, ear.y * h]
        shoulder_xy = [shoulder.x * w, shoulder.y * h]
        hip_xy = [hip.x * w, hip.y * h]

        angle = calculate_angle(ear_xy, shoulder_xy, hip_xy)

        mp_draw.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        cv2.putText(
            frame,
            f"Neck Angle: {int(angle)}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2)

        cv2.putText(
            frame,
            "Press 0 to record GOOD posture " \
            "Press 1 to record BAD posture  ",
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2)
        cv2.imshow("Posture Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break

    if key in [48, 49] and angle is not None:
        label = 0 if key == 48 else 1
        df = pd.DataFrame([[angle, label]], columns=["neck_angle", "label"])
        df.to_csv(csv_file, mode="a", header=False, index=False)
        print(f"Saved → Angle: {int(angle)} | Label: {label}")

cap.release()
cv2.destroyAllWindows()
