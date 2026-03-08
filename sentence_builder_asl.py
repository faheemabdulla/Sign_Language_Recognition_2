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
CONFIDENCE_THRESHOLD = 0.90  # Increased to prevent accidental garbage predictions
STABILITY_FRAMES = 8      # Reduced drastically to make typing letters very fast
CLEAR_ALL_THRESHOLD = 45  # Number of frames to hold 'del' to clear everything
SILENCE_TIMEOUT = 3.0        # Exactly 3 seconds pause to trigger speech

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
empty_frames = 0

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Restore horizontal flip for a natural "mirror" feeling
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    predicted_char = "..."

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            row_normal = []
            row_flipped = []
            
            # Calculate the center X of the hand to flip around
            cx = np.mean([lm.x for lm in hand_landmarks.landmark])

            for lm in hand_landmarks.landmark:
                row_normal.extend([lm.x, lm.y])
                # Flip X coordinate horizontally around the hand's center point
                row_flipped.extend([(2 * cx) - lm.x, lm.y])

            # Normalize coordinates to fix accuracy issues (scale/position independent)
            try:
                from preprocess_landmarks import normalize_landmarks
                row_normal = normalize_landmarks(row_normal)
                row_flipped = normalize_landmarks(row_flipped)
            except ImportError:
                pass

            input_data_normal = np.array(row_normal).reshape(1, 42)
            input_data_flipped = np.array(row_flipped).reshape(1, 42)
            
            prediction_normal = model.predict(input_data_normal, verbose=0)
            prediction_flipped = model.predict(input_data_flipped, verbose=0)

            # Pick the prediction with the highest confidence
            if np.max(prediction_normal) > np.max(prediction_flipped):
                best_prediction = prediction_normal
            else:
                best_prediction = prediction_flipped

            if np.max(best_prediction) > CONFIDENCE_THRESHOLD:
                predicted_char = label_encoder.inverse_transform(
                    [np.argmax(best_prediction)])[0]
                
                # We saw a valid sign, so reset the "empty frames" counter
                empty_frames = 0
                # CRITICAL FIX: Reset the action timer ANY time a valid sign is seen
                # This explicitly prevents the 3-second auto-speak from running while signing
                last_action_time = time.time()
                has_spoken = False

                if predicted_char == current_sign:
                    count += 1
                else:
                    current_sign = predicted_char
                    count = 0

                # --- IMPROVED DELETE & CLEAR LOGIC ---
                if predicted_char == "del" and count >= STABILITY_FRAMES:
                    # Initial delete (One character)
                    if count == STABILITY_FRAMES:
                        sentence = sentence[:-1]
                        last_action_time = time.time()
                    
                    # LONG PRESS: Clear All
                    elif count >= CLEAR_ALL_THRESHOLD:
                        sentence = ""
                        count = 0 # Reset count so it doesn't loop clearing
                        last_added = "" # Release lock to type anything next
                
                # Normal Character/Space addition
                elif count >= STABILITY_FRAMES and predicted_char != "nothing" and predicted_char != last_added:
                    if predicted_char == "space":
                        sentence += " "
                    elif predicted_char != "del": # Already handled del above
                        sentence += predicted_char

                    last_added = predicted_char
                    last_action_time = time.time()
                    count = 0
            else:
                predicted_char = "Searching..."
                count = 0
                
                # If confidence drops below threshold (e.g., dropping hand or transitioning)
                # We start counting. After ~0.5s of no valid sign, we clear 'last_added'
                # so the user can sign the exact same letter again (e.g., "L" -> Drop Hand -> "L")
                empty_frames += 1
                if empty_frames > 15:
                    last_added = ""
    else:
        count = 0
        empty_frames += 1
        if empty_frames > 15:
            last_added = ""

    # --- AUTO-SPEAK LOGIC ---
    time_since_last = time.time() - last_action_time
    # When 3.0 seconds pass with no new additions/deletions, speak the sentence aloud
    if time_since_last > SILENCE_TIMEOUT and not has_spoken and sentence.strip() != "":
        speak_full_sentence(sentence)
        has_spoken = True

    # --- UI LAYOUT ---
    cv2.rectangle(frame, (0, 0), (280, 110), (50, 50, 50), -1)
    cv2.putText(frame, f"LETTER: {predicted_char}", (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    # Standard Stability Bar
    if count > 0:
        bar_len = int((min(count, STABILITY_FRAMES) / STABILITY_FRAMES) * 200)
        cv2.rectangle(frame, (15, 60), (215, 75), (100, 100, 100), -1)
        cv2.rectangle(frame, (15, 60), (15 + bar_len, 75), (0, 255, 255), -1)

    # IMPROVEMENT: Red "Clear All" Progress Bar
    if predicted_char == "del" and count > STABILITY_FRAMES:
        clear_progress = int(((count - STABILITY_FRAMES) / (CLEAR_ALL_THRESHOLD - STABILITY_FRAMES)) * 200)
        cv2.putText(frame, "HOLD TO CLEAR ALL", (15, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.rectangle(frame, (15, 100), (215, 105), (50, 50, 100), -1)
        cv2.rectangle(frame, (15, 100), (15 + clear_progress, 105), (0, 0, 255), -1)

    # Bottom Sentence Display
    cv2.rectangle(frame, (0, h - 80), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, f"SENTENCE: {sentence}", (20, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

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

# Cleanup MP3s
pygame.mixer.music.unload()
for f in os.listdir():
    if f.startswith("sentence_") and f.endswith(".mp3"):
        try:
            os.remove(f)
        except:
            pass