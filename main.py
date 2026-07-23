import cv2
import mediapipe as mp
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

pose = mp_pose.Pose()

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        mp_draw.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS)

        lm = results.pose_landmarks.landmark

        h, w, _ = frame.shape

        ear = lm[mp_pose.PoseLandmark.LEFT_EAR]
        shoulder = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
        hip = lm[mp_pose.PoseLandmark.LEFT_HIP]

        ear_xy = (int(ear.x * w), int(ear.y * h))
        shoulder_xy = (int(shoulder.x * w), int(shoulder.y * h))
        hip_xy = (int(hip.x * w), int(hip.y * h))

        cv2.circle(frame, ear_xy, 8, (0, 0, 255), -1)
        cv2.circle(frame, shoulder_xy, 8, (0, 255, 0), -1)
        cv2.circle(frame, hip_xy, 8, (255, 0, 0), -1)

        cv2.line(frame, ear_xy, shoulder_xy, (255, 255, 255), 2)
        cv2.line(frame, shoulder_xy, hip_xy, (255, 255, 255), 2)

    cv2.imshow("Posture Keypoints", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
