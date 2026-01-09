import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle
import os
import time
from gtts import gTTS
import pygame

# --- CONFIGURATION ---
MODEL_PATH = 'sign_language_model.h5'
LABEL_ENCODER_PATH = 'label_encoder.pickle'
CONFIDENCE_THRESHOLD = 0.75
STABILITY_FRAMES = 12
SILENCE_TIMEOUT = 6.0
HOVER_THRESHOLD = 1.5  # Seconds to hold over button to trigger

# --- INITIALIZE AUDIO ---
pygame.mixer.init()

def speak_full_sentence(text):
    try:
        clean_text = text.lower().strip()
        if not clean_text: return
        filename = f"sentence_{int(time.time() * 1000)}.mp3"
        tts = gTTS(text=clean_text, lang='en')
        tts.save(filename)
        pygame.mixer.music.load(filename)
        pygame.mixer.music.play()
    except Exception as e:
        print(f"Audio Error: {e}")

# --- LOAD RESOURCES ---
model = tf.keras.models.load_model(MODEL_PATH)
with open(LABEL_ENCODER_PATH, 'rb') as f:
    label_encoder = pickle.load(f)

# --- SETUP MEDIAPIPE ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
# Set to 2 hands to allow for the "Reset" gesture
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)

# --- VARIABLES ---
sentence = ""
current_sign = ""
count = 0
last_added = ""
last_action_time = time.time()
has_spoken = True
hover_start_time = 0

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    predicted_char = "..."
    finger_tip_x, finger_tip_y = 0, 0

    # --- 1. TWO HANDS DETECTED = RESET ---
    if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2:
        sentence = ""
        predicted_char = "RESETTING..."
        count = 0

    # --- 2. SINGLE HAND DETECTION (PREDICTION) ---
    elif results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0] # Focus on the main hand
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Get index finger tip for the "Delete" button
        finger_tip_x = int(hand_landmarks.landmark[8].x * w)
        finger_tip_y = int(hand_landmarks.landmark[8].y * h)

        row = []
        for lm in hand_landmarks.landmark:
            row.extend([lm.x, lm.y])

        input_data = np.array(row).reshape(1, 1, 42)
        prediction = model.predict(input_data, verbose=0)

        if np.max(prediction) > CONFIDENCE_THRESHOLD:
            predicted_char = label_encoder.inverse_transform([np.argmax(prediction)])[0]

            if predicted_char == current_sign:
                count += 1
            else:
                current_sign = predicted_char
                count = 0

            if count >= STABILITY_FRAMES:
                if predicted_char != "nothing" and predicted_char != last_added:
                    if predicted_char == "space": sentence += " "
                    elif predicted_char == "del": sentence = sentence[:-1]
                    else: sentence += predicted_char

                    last_added = predicted_char
                    last_action_time = time.time()
                    has_spoken = False
                    count = 0
        else:
            predicted_char = "Searching..."
            count = 0
    else:
        last_added = ""
        count = 0

    # --- 3. VIRTUAL DELETE BUTTON LOGIC ---
    # Button box in top right
    cv2.rectangle(frame, (w-160, 100), (w-20, 180), (0, 0, 255), 2)
    cv2.putText(frame, "HOLD TO", (w-145, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(frame, "DELETE", (w-145, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Check if finger is inside the red box
    if (w-160 < finger_tip_x < w-20) and (100 < finger_tip_y < 180):
        if hover_start_time == 0:
            hover_start_time = time.time()
        
        # Draw a progress bar for the button
        progress = int(((time.time() - hover_start_time) / HOVER_THRESHOLD) * 140)
        cv2.rectangle(frame, (w-155, 170), (w-155 + progress, 175), (0, 255, 0), -1)

        if time.time() - hover_start_time > HOVER_THRESHOLD:
            sentence = sentence[:-1]
            hover_start_time = 0 # Reset
            time.sleep(0.5) # Small pause so it doesn't delete everything at once
    else:
        hover_start_time = 0

    # --- AUTO-SPEAK LOGIC ---
    time_since_last = time.time() - last_action_time
    if time_since_last > SILENCE_TIMEOUT and not has_spoken and sentence.strip() != "":
        speak_full_sentence(sentence)
        has_spoken = True

    # --- UI DRAWING ---
    cv2.rectangle(frame, (0, 0), (250, 90), (50, 50, 50), -1)
    cv2.putText(frame, f"LETTER: {predicted_char}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    if count > 0:
        bar_len = int((count / STABILITY_FRAMES) * 200)
        cv2.rectangle(frame, (15, 60), (215, 75), (100, 100, 100), -1)
        cv2.rectangle(frame, (15, 60), (15 + bar_len, 75), (0, 255, 255), -1)

    cv2.rectangle(frame, (0, h - 80), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, f"SENTENCE: {sentence}", (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    cv2.imshow('Sign Language Sentence Builder', frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'): break
    elif key == ord('c'):
        sentence = ""
        has_spoken = True

cap.release()
cv2.destroyAllWindows()