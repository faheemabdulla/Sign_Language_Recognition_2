import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import pyttsx3
import threading

# --- 1. INITIALIZE ---
model = load_model('word_model.h5')

# THIS MUST MATCH YOUR TRAINING SCRIPT ORDER EXACTLY
actions = np.array(['hello', 'thanks', 'iloveyou', 'nothing', 'yes', 'no'])

# Dictionary for the Text-to-Speech engine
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
CONFIDENCE_THRESHOLD = 0.7 
STABILITY_FRAMES = 5      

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
    
    keypoints = np.zeros(63)
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        
        ref_x, ref_y = hand_landmarks.landmark[0].x, hand_landmarks.landmark[0].y
        coords = []
        for lm in hand_landmarks.landmark:
            coords.append(lm.x - ref_x)
            coords.append(lm.y - ref_y)
            coords.append(lm.z)
        keypoints = np.array(coords).flatten()
    
    sequence.append(keypoints)
    sequence = sequence[-SEQUENCE_LENGTH:]
    
    display_text = "Analyzing..."

    if len(sequence) == SEQUENCE_LENGTH:
        res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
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

            if len(predictions) >= STABILITY_FRAMES:
                if all(p == predicted_word for p in predictions[-STABILITY_FRAMES:]):
                    
                    # Prevent repeating the same word over and over
                    if predicted_word != last_spoken_word:
                        speak(predicted_word)
                        sentence.append(predicted_word)
                        last_spoken_word = predicted_word 
                    
                    predictions = [] 

    # --- 4. UI ---
    cv2.rectangle(frame, (0,0), (640, 40), (245, 117, 16), -1)
    cv2.putText(frame, f'Sign: {display_text}', (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2, cv2.LINE_AA)
    
    # Show the last few words at the bottom
    cv2.putText(frame, " ".join(sentence[-5:]), (10, 450), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow('6-Word SLR System', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()