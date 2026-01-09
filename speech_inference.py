import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle
import pyttsx3
import threading

# --- CONFIGURATION ---
MODEL_PATH = 'sign_language_model.h5'
LABEL_ENCODER_PATH = 'label_encoder.pickle'
CONFIDENCE_THRESHOLD = 0.75  # Lowered slightly to help detect "A" better
STABILITY_FRAMES = 15        # Wait ~0.5 seconds before speaking

# --- SETUP TEXT-TO-SPEECH ---
try:
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)    # Speed
    engine.setProperty('volume', 1.0)  # Volume
except Exception as e:
    print(f"Warning: TTS Engine error: {e}")

# Function to speak without freezing the video
def speak_text(text):
    def run():
        try:
            engine.say(text)
            engine.runAndWait()
        except:
            pass
    thread = threading.Thread(target=run)
    thread.start()

# --- LOAD RESOURCES ---
print("Loading model and labels...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABEL_ENCODER_PATH, 'rb') as f:
        label_encoder = pickle.load(f)
except Exception as e:
    print(f"Error loading files: {e}")
    exit()

# --- SETUP MEDIAPIPE ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# --- VARIABLES ---
cap = cv2.VideoCapture(0)
current_sign = ""    # Current pending prediction
count = 0            # Stability counter
last_spoken = ""     # Memory of what we just said

print("Starting System... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # 1. Prepare Image
    frame = cv2.flip(frame, 1)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    
    predicted_text = "..."
    
    # 2. If Hand Detected
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Extract Data
            row = []
            for lm in hand_landmarks.landmark:
                row.append(lm.x)
                row.append(lm.y)
            
            input_data = np.array(row).reshape(1, 1, 42)