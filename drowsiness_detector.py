"""
drowsiness_detector.py
------------------------
Real-time Anti-Sleep Alarm System.

Flow:
1. Capture live video from webcam
2. Detect face using Haar Cascade
3. Detect eyes within the face region
4. Crop each eye and pass it through the trained CNN model
5. If eyes stay "closed" continuously beyond a time threshold -> trigger alarm
6. Alarm stops automatically once eyes are open again

Run with: python drowsiness_detector.py
Press 'q' to quit.
"""

import cv2
import numpy as np
import time
import os
# pyrefly: ignore [missing-import]
import pygame
from tensorflow.keras.models import load_model

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
FACE_CASCADE_PATH = "haarcascades/haarcascade_frontalface_default.xml"
EYE_CASCADE_PATH = "haarcascades/haarcascade_eye.xml"
MODEL_PATH = "models/eye_model.h5"
ALARM_SOUND_PATH = "alarm/alarm.wav"

IMG_SIZE = (64, 64)              # must match the size used during training
CLOSED_THRESHOLD = 0.5           # prediction value above this = considered "closed"
CLOSED_TIME_LIMIT = 2.0          # seconds eyes can stay closed before alarm triggers
SMOOTHING_WINDOW = 5             # number of recent frames used to smooth predictions (reduces false alarms)
CAMERA_INDEX = 0                 # change to 1 or 2 if you have multiple cameras

# ---------------------------------------------------------
# VALIDATE REQUIRED FILES EXIST (helpful error messages)
# ---------------------------------------------------------
for path in [FACE_CASCADE_PATH, EYE_CASCADE_PATH, MODEL_PATH, ALARM_SOUND_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")

# ---------------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------------
print("Loading face and eye detectors...")
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
eye_cascade = cv2.CascadeClassifier(EYE_CASCADE_PATH)

print("Loading trained CNN model...")
model = load_model(MODEL_PATH)

# ---------------------------------------------------------
# SETUP ALARM (Pygame)
# ---------------------------------------------------------
pygame.mixer.init()
pygame.mixer.music.load(ALARM_SOUND_PATH)

def start_alarm():
    """Plays the alarm sound in an infinite loop if not already playing."""
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.play(-1)  # -1 means loop forever

def stop_alarm():
    """Stops the alarm sound."""
    if pygame.mixer.music.get_busy():
        pygame.mixer.music.stop()

# ---------------------------------------------------------
# STATE VARIABLES
# ---------------------------------------------------------
closed_start_time = None   # timestamp when eyes first became closed
alarm_on = False           # whether alarm is currently playing
prediction_history = []    # stores recent predictions for smoothing

# ---------------------------------------------------------
# START WEBCAM
# ---------------------------------------------------------
print("Starting webcam... Press 'q' to quit.")
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Try changing CAMERA_INDEX to 1 or 2.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from webcam.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect face(s) in the frame
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5, minSize=(80, 80)
    )

    eyes_predictions = []  # predictions for all eyes found in this frame

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # Crop face region (search for eyes only inside the face, not the full frame)
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = frame[y:y + h, x:x + w]

        eyes = eye_cascade.detectMultiScale(
            roi_gray, scaleFactor=1.1, minNeighbors=8, minSize=(20, 20)
        )

        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

            # Crop just the eye region from the grayscale face image
            eye_img = roi_gray[ey:ey + eh, ex:ex + ew]

            # Skip invalid/empty crops (can happen at frame edges)
            if eye_img.size == 0:
                continue

            # Preprocess to match model's expected input
            eye_img = cv2.resize(eye_img, IMG_SIZE)
            eye_img = eye_img.astype("float32") / 255.0
            eye_img = eye_img.reshape(1, IMG_SIZE[0], IMG_SIZE[1], 1)

            # Predict: value close to 1 = closed, close to 0 = open
            # (based on class_indices printed during training)
            pred = model.predict(eye_img, verbose=0)[0][0]
            eyes_predictions.append(pred)

    # -------------------------------------------------------
    # DROWSINESS DECISION LOGIC
    # -------------------------------------------------------
    if len(eyes_predictions) > 0:
        # Average prediction across both eyes for this frame
        frame_avg = np.mean(eyes_predictions)

        # Add to smoothing window (reduces false alarms from single bad frames)
        prediction_history.append(frame_avg)
        if len(prediction_history) > SMOOTHING_WINDOW:
            prediction_history.pop(0)

        smoothed_pred = np.mean(prediction_history)

        if smoothed_pred > CLOSED_THRESHOLD:
            # Eyes considered CLOSED
            if closed_start_time is None:
                closed_start_time = time.time()

            elapsed = time.time() - closed_start_time

            cv2.putText(frame, f"Eyes Closed: {elapsed:.1f}s", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            if elapsed >= CLOSED_TIME_LIMIT:
                if not alarm_on:
                    start_alarm()
                    alarm_on = True
                cv2.putText(frame, "WAKE UP!", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        else:
            # Eyes considered OPEN -> reset everything
            closed_start_time = None
            if alarm_on:
                stop_alarm()
                alarm_on = False
            cv2.putText(frame, "Eyes Open", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        # No eyes detected this frame (e.g., face turned away)
        cv2.putText(frame, "No Eyes Detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        # Note: we do NOT reset closed_start_time here, since a brief
        # detection failure shouldn't cancel an ongoing drowsy state.

    # Display alarm status on screen
    status_text = "ALARM: ON" if alarm_on else "ALARM: OFF"
    status_color = (0, 0, 255) if alarm_on else (0, 255, 0)
    cv2.putText(frame, status_text, (10, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

    cv2.imshow("Anti-Sleep Alarm System", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------------------------------------------------------
# CLEANUP
# ---------------------------------------------------------
stop_alarm()
cap.release()
cv2.destroyAllWindows()
print("Application closed.")