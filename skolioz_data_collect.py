import cv2
import mediapipe as mp
import csv
import os

dosya_adi = 'skolioz_data.csv'

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

if not os.path.exists(dosya_adi):
    with open(dosya_adi, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['class_name', 'shoulder_slope', 'hip_slope', 'posture_type'])

cap = cv2.VideoCapture(0)

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        shoulder_slope = 0
        hip_slope = 0

        try:
            landmarks = results.pose_landmarks.landmark
            
            
            shoulder_slope = abs(landmarks[11].y - landmarks[12].y)
            
            hip_slope = abs(landmarks[23].y - landmarks[24].y)

            cv2.putText(image, f"Shoulder Diffrence: {shoulder_slope:.4f}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(image, f"Hip Diffrence: {hip_slope:.4f}", (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        except:
            pass

        cv2.putText(image, "TAB KEYS TO RECORD:", (10, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(image, "'z': Standing-Healty", (10, 425), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(image, "'x': Standing-Skolioz", (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
        cv2.putText(image, "'c': Sitting-Healty", (250, 425), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(image, "'v': Sitting-Skolioz", (250, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
        cv2.putText(image, "Exit: ESC or q", (10, 475), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow('DATA COLLECTING FOR SKOLIOZ', image)

        k = cv2.waitKey(1) & 0xFF
        
        if k == ord('q') or k == 27: 
            break
        
        elif k in [ord('z'), ord('x'), ord('c'), ord('v')]:
            if k == ord('z'):
                label = 'Healty'
                posture = 'Standing'
            elif k == ord('x'):
                label = 'Skolioz'
                posture = 'Standing'
            elif k == ord('c'):
                label = 'Healty'
                posture = 'Sitting'
            elif k == ord('v'):
                label = 'Skolioz'
                posture = 'Sitting'

            with open(dosya_adi, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([label, shoulder_slope, hip_slope, posture])
            
            print(f"Saved: {posture} - {label} | Shoulder: {shoulder_slope:.3f} Hip: {hip_slope:.3f}")

cap.release()
cv2.destroyAllWindows()