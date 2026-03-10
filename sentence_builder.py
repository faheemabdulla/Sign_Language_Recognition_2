import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import pyttsx3
import threading
import os

# --- 1. INITIALIZE ---
# Load your 2D model (Input shape: 42)
model = load_model('word_static_model.h5')

# Actions MUST match the order in your train_model_word.py script
actions = np.array(['hello', 'thanks', 'iloveyou', 'nothing', 'yes', 'no'])

PRONUNCIATION = {
    'hello': 'Hello',
    'thanks': 'Thank you',
    'iloveyou': 'I love you',
    'nothing': '',
    'yes': 'Yes',
    'no': 'No'
}

# --- 2. SETTINGS ---
SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.88  # Raised: reject uncertain predictions
STABILITY_FRAMES = 12        # Raised: need more consistent frames before committing

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# State Variables
sequence = []
predictions = []
sentence = []
last_spoken_word = "" 
speech_lock = threading.Lock()

def speak(text):
    """Threaded speech to prevent the camera from freezing"""
    if not text or text == 'nothing':
        return

    def run_speech():
        if speech_lock.acquire(blocking=False):
            try:
                temp_engine = pyttsx3.init()
                temp_engine.setProperty('rate', 150)
                speech_text = PRONUNCIATION.get(text, text)
                temp_engine.say(speech_text)
                temp_engine.runAndWait()
                temp_engine.stop()
            finally:
                speech_lock.release()

    threading.Thread(target=run_speech, daemon=True).start()

# --- 3. MAIN LOOP ---
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    
    # Initialize keypoints as 42 zeros (21 points * 2 dimensions)
    keypoints = np.zeros(42) 
    
    display_text = "Searching..."
    
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        
        # NORMALIZATION: Wrist (landmark 0) as origin and aspect-ratio scaling
        row = []
        for lm in hand_landmarks.landmark:
            row.extend([lm.x, lm.y])
            
        try:
            from preprocess_landmarks import normalize_landmarks
            normalized_row = normalize_landmarks(row)
        except ImportError:
            normalized_row = row
            
        keypoints = np.array(normalized_row).flatten()
    
    # INSTANT PREDICTION (No Buffer Needed)
    if results.multi_hand_landmarks:
        # Instead of sequence buffering, we reshape the single frame to (1, 42)
        input_data = np.array(keypoints).reshape(1, 42)
        res = model.predict(input_data, verbose=0)[0]
        
        idx = np.argmax(res)
        confidence = res[idx]
        predicted_word = actions[idx]

        if confidence > CONFIDENCE_THRESHOLD:
            display_text = f"{predicted_word} ({confidence*100:.0f}%)"
            
            if predicted_word == 'nothing':
                last_spoken_word = "" 
                predictions = []
            else:
                predictions.append(predicted_word)

            # Check if we've seen the same sign for enough frames to be stable
            if len(predictions) >= STABILITY_FRAMES:
                if all(p == predicted_word for p in predictions[-STABILITY_FRAMES:]):
                    if predicted_word != last_spoken_word:
                        speak(predicted_word)
                        sentence.append(predicted_word)
                        last_spoken_word = predicted_word 
                    
                    predictions = [] # Reset after a successful detection

    # --- 4. UI ---
    # Header display
    cv2.rectangle(frame, (0,0), (640, 45), (245, 117, 16), -1)
    cv2.putText(frame, f'Sign: {display_text}', (15, 32), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2, cv2.LINE_AA)
    
    # Bottom sentence bar
    cv2.rectangle(frame, (0, 430), (640, 480), (50, 50, 50), -1)
    cv2.putText(frame, "Sent: " + " ".join(sentence[-5:]), (15, 465), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow('6-Word SLR System (2D Mode)', frame)
    
    # Exit on 'q' or clear sentence on 'c'
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'): 
        break
    elif key == ord('c'):
        sentence = []
        last_spoken_word = ""

cap.release()
cv2.destroyAllWindows()