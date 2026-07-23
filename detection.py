import cv2
import mediapipe as mp
import numpy as np
import joblib
import pandas as pd
import sys
import os
import sklearn
from sklearn.ensemble import RandomForestClassifier

def get_resource_path(relative_path):
    if getattr(sys, 'frozen', False):
        application_path = os.path.dirname(sys.executable)
    else:
        application_path = os.path.dirname(os.path.abspath(__file__))
    
    return os.path.join(application_path, relative_path)

model_path = get_resource_path("model.pkl")

try:
    model = joblib.load(model_path)
except FileNotFoundError:
    print(f"ERROR! MODEL FILE IS MISSING\nSEARCHING ON: {model_path}")
    print("ENSURE THAT MODEL.PK AND DETECTION.EXE ARE IN SAME FOLDER.")
    input("TAB TO ENTER FOR EXIT")
    sys.exit()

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

cap = cv2.VideoCapture(0)

bad_posture_frames = 0
FPS_THRESHOLD = 30 

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark

        ear = lm[mp_pose.PoseLandmark.LEFT_EAR]
        shoulder = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
        hip = lm[mp_pose.PoseLandmark.LEFT_HIP]

        ear_xy = [ear.x * w, ear.y * h]
        shoulder_xy = [shoulder.x * w, shoulder.y * h]
        hip_xy = [hip.x * w, hip.y * h]

        angle = calculate_angle(ear_xy, shoulder_xy, hip_xy)
        
        prediction = model.predict(pd.DataFrame([[angle]], columns=["neck_angle"]))[0]
        
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        if prediction == 1:
            bad_posture_frames += 1
        else:
            bad_posture_frames = 0

        if bad_posture_frames > FPS_THRESHOLD:
            cv2.putText(frame, "BAD POSTURE!" \
            "TRY TO STAND UPRIGHT", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 10)
        else:
            cv2.putText(frame, "GOOD POSTURE", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        cv2.putText(frame, f"NECK ANGLE = {int(angle)}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    cv2.imshow("AI POSTURE ANALYZER", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()