import cv2
import mediapipe as mp
import pickle
import pandas as pd
import numpy as np
import os
import sys  
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

model_file_name = 'skolioz_model.pkl'
model_file_path = resource_path(model_file_name)

if not os.path.exists(model_file_path):
    if os.path.exists(model_file_name):
        model_file_path = model_file_name
    else:
        print(f"HATA: '{model_file_name}' bulunamadi!")
        input("Cikmak icin Enter'a basin...")
        exit()

try:
    with open(model_file_path, 'rb') as f:
        model = pickle.load(f)
    print("AI Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    import traceback
    traceback.print_exc()
    input("Cikmak icin Enter'a basin...")
    exit()

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

def calculate_angle(a, b, c):
    a = np.array(a) 
    b = np.array(b)
    c = np.array(c)
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360-angle
    return angle

cap = cv2.VideoCapture(0)

risk_counter = 0        
RISK_THRESHOLD = 20     
risk_confirmed = False  
posture_status = "Unknown"

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        try:
            landmarks = results.pose_landmarks.landmark
            l_shoulder = [landmarks[11].x, landmarks[11].y]
            r_shoulder = [landmarks[12].x, landmarks[12].y]
            l_hip = [landmarks[23].x, landmarks[23].y]
            r_hip = [landmarks[24].x, landmarks[24].y]
            l_knee = [landmarks[25].x, landmarks[25].y]
            l_ankle = [landmarks[27].x, landmarks[27].y]

            shoulder_slope = abs(l_shoulder[1] - r_shoulder[1])
            hip_slope = abs(l_hip[1] - r_hip[1])

            try:
                knee_angle = calculate_angle(l_hip, l_knee, l_ankle)
                if knee_angle > 160:
                    posture_code = 1 
                    posture_status = "STANDING"
                else:
                    posture_code = 0 
                    posture_status = "SITTING"
            except:
                posture_code = 0
                posture_status = "SITTING (Hidden)"

            input_data = pd.DataFrame([[shoulder_slope, hip_slope, posture_code]], 
                                      columns=['shoulder_slope', 'hip_slope', 'posture_code'])
            
            raw_prediction = model.predict(input_data)[0]

            if raw_prediction == 'Skolioz':
                risk_counter += 1
            else:
                risk_counter = 0 
                risk_confirmed = False

            if risk_counter > RISK_THRESHOLD:
                risk_confirmed = True
            
            if risk_confirmed:
                cv2.rectangle(image, (0, 0), (w, h), (0, 0, 255), 30)
                box_color = (0, 0, 255) 
                text_color = (255, 255, 255)
                status_text = "SKOLIOZ RISK!"
                line_color = (0, 0, 255)
            else:
                box_color = (0, 255, 0) 
                text_color = (0, 0, 0)
                status_text = "HEALTY"
                line_color = (0, 255, 0)

            cv2.rectangle(image, (0,0), (350, 110), box_color, -1)
            cv2.putText(image, f"POSTURE: {posture_status}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1)
            cv2.putText(image, status_text, (10, 70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2)
            cv2.putText(image, f"Shoulder: {shoulder_slope:.2f} | Counter: {risk_counter}", (10, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
            cv2.line(image, (int(l_shoulder[0]*w), int(l_shoulder[1]*h)),
                            (int(r_shoulder[0]*w), int(r_shoulder[1]*h)), line_color, 4)
            cv2.line(image, (int(l_hip[0]*w), int(l_hip[1]*h)),
                            (int(r_hip[0]*w), int(r_hip[1]*h)), line_color, 4)

        except Exception as e:
            pass

        cv2.putText(image, "EXIT: ESC", (w-150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow('AI SKOLIOZ ANALYZER', image)

        if cv2.waitKey(1) & 0xFF == 27: 
            break

cap.release()
cv2.destroyAllWindows()