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

# --- INITIALIZE AUDIO ---
pygame.mixer.init()


def speak_full_sentence(text):
    try:
        clean_text = text.lower().strip()
        if not clean_text:
            return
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
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1, min_detection_confidence=0.5)

# --- VARIABLES ---
sentence = ""
current_sign = ""
count = 0
last_added = ""
last_action_time = time.time()
has_spoken = True

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    predicted_char = "..."

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            row = []
            for lm in hand_landmarks.landmark:
                row.extend([lm.x, lm.y])

            input_data = np.array(row).reshape(1, 1, 42)
            prediction = model.predict(input_data, verbose=0)

            if np.max(prediction) > CONFIDENCE_THRESHOLD:
                predicted_char = label_encoder.inverse_transform(
                    [np.argmax(prediction)])[0]

                if predicted_char == current_sign:
                    count += 1
                else:
                    current_sign = predicted_char
                    count = 0

                if count >= STABILITY_FRAMES:
                    if predicted_char != "nothing" and predicted_char != last_added:
                        if predicted_char == "space":
                            sentence += " "
                        elif predicted_char == "del":
                            sentence = sentence[:-1]
                        else:
                            sentence += predicted_char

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

    # --- AUTO-SPEAK LOGIC ---
    time_since_last = time.time() - last_action_time
    if time_since_last > SILENCE_TIMEOUT and not has_spoken and sentence.strip() != "":
        speak_full_sentence(sentence)
        has_spoken = True

    # --- NEW UI LAYOUT ---

    # 1. TOP CORNER: Current Letter Detection
    # Semi-transparent box for the corner info
    cv2.rectangle(frame, (0, 0), (250, 90), (50, 50, 50), -1)
    cv2.putText(frame, f"LETTER: {predicted_char}", (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    # Stability Progress Bar in the corner box
    if count > 0:
        bar_len = int((count / STABILITY_FRAMES) * 200)
        cv2.rectangle(frame, (15, 60), (215, 75), (100, 100, 100), -1)
        cv2.rectangle(frame, (15, 60), (15 + bar_len, 75), (0, 255, 255), -1)

    # 2. BOTTOM: Full Sentence Display
    cv2.rectangle(frame, (0, h - 80), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, f"SENTENCE: {sentence}", (20, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    # 3. TOP RIGHT: Auto-Speak Timer
    if not has_spoken and sentence.strip() != "":
        timer_bar = int((time_since_last / SILENCE_TIMEOUT) * 150)
        cv2.putText(frame, "SPEAKING SOON", (w-180, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.rectangle(frame, (w-180, 40), (w-30, 50), (50, 50, 50), -1)
        cv2.rectangle(frame, (w-180, 40),
                      (w-180 + timer_bar, 50), (0, 0, 255), -1)

    cv2.imshow('Sign Language Sentence Builder', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        sentence = ""
        has_spoken = True

cap.release()
cv2.destroyAllWindows()

# Cleanup
pygame.mixer.music.unload()
for f in os.listdir():
    if f.startswith("sentence_") and f.endswith(".mp3"):
        try:
            os.remove(f)
        except:
            pass
