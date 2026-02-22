import argparse
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle
import os
import time
from gtts import gTTS
import pygame

# --- ARGUMENT PARSING ---
parser = argparse.ArgumentParser(description='Run Sign Language Sentence Builder')
parser.add_argument('--model', type=str, default='malayalam_static_model.h5', help='Path to the model file')
parser.add_argument('--labels', type=str, default='malayalam_static_label_encoder.pickle', help='Path to the label encoder file')
args = parser.parse_args()

from PIL import Image, ImageDraw, ImageFont

# --- MALAYALAM MAPPING ---
# User saves as 'a', 'b', 'ka' -> We display 'അ', 'ബ', 'ക'
malayalam_map = {
    "a": "അ", "aa": "ആ", "i": "ഇ", "ee": "ഈ", "u": "ഉ", "oo": "ഊ",
    "r": "ഋ", "e": "എ", "ae": "ഏ", "ai": "ഐ", "o": "ഒ", "oa": "ഓ",
    "au": "ഔ", "am": "അം", "ah": "അഃ",
    "ka": "ക", "kha": "ഖ", "ga": "ഗ", "gha": "ഘ", "nga": "ങ",
    "cha": "ച", "chha": "ഛ", "ja": "ജ", "jha": "ഝ", "nja": "ഞ",
    "ta": "ട", "tha": "ഠ", "da": "ഡ", "dha": "ഢ", "na": "ണ",
    "tha2": "ത", "thha": "ഥ", "da2": "ദ", "dha2": "ധ", "na2": "ന",
    "pa": "പ", "pha": "ഫ", "ba": "ബ", "bha": "ഭ", "ma": "മ",
    "ya": "യ", "ra": "ര", "la": "ല", "va": "വ", "sha": "ശ",
    "sha2": "ഷ", "sa": "സ", "ha": "ഹ", "la2": "ള", "zha": "ഴ", "ra2": "റ",
    "space": " ", "del": "DEL", "nothing": ""
}

def put_text_pil(img, text, position, font_size=40, color=(255, 255, 255)):
    # Convert CV2 (BGR) to PIL (RGB)
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    # Try loading a Malayalam-supporting font. 
    # Prioritize the local NotoSans file.
    try:
        font_path = os.path.join(os.getcwd(), "NotoSansMalayalam-Regular.ttf")
        if not os.path.exists(font_path):
             print(f"DEBUG: Font not found at {font_path}")
             # Try simple filename if in same folder
             font_path = "NotoSansMalayalam-Regular.ttf"
        
        font = ImageFont.truetype(font_path, font_size)
    except Exception as e:
        print(f"DEBUG: Font Load Error: {e}")
    except:
        try:
            font = ImageFont.truetype("Nirmala.ttf", font_size)
        except:
            try:
                 font = ImageFont.truetype("arialuni.ttf", font_size)
            except:
                 font = ImageFont.load_default() # Fallback

    draw.text(position, text, font=font, fill=color)
    
    # Convert back to CV2 (BGR)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# --- CONFIGURATION ---
MODEL_PATH = args.model
LABEL_ENCODER_PATH = args.labels
CONFIDENCE_THRESHOLD = 0.75
STABILITY_FRAMES = 35 # ~1.2 seconds of holding to confirm
COOLDOWN_FRAMES = 45  # ~1.5 seconds wait after confirming
CLEAR_ALL_THRESHOLD = 45 
SILENCE_TIMEOUT = 6.0

# --- INITIALIZE AUDIO ---
pygame.mixer.init()

import io

def speak_full_sentence(text):
    try:
        clean_text = text.lower().strip()
        if not clean_text: return
        
        lang = 'ml'
        tts = gTTS(text=clean_text, lang=lang)
        
        # Save audio to memory instead of a file
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        
        pygame.mixer.music.load(fp, 'mp3')
        pygame.mixer.music.play()
    except Exception as e:
        print(f"Audio Error: {e}")

# --- LOAD RESOURCES ---
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABEL_ENCODER_PATH, 'rb') as f:
        label_encoder = pickle.load(f)
except Exception as e:
    print(f"Error loading model/labels: {e}")
    exit()

# --- SETUP MEDIAPIPE ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# --- VARIABLES ---
sentence = ""
current_sign = ""
count = 0
cooldown_counter = 0
last_added = ""
last_action_time = time.time()
has_spoken = True

sequence_buffer = [] # Buffer for sliding window (dynamic signs)

# Check model input shape to determine mode
input_shape = model.input_shape
is_sequence_model = False

# FORCE STATIC MODE for Stability
print("Forcing Static Frame Model (ASL/Malayalam Static)")
SEQUENCE_LENGTH = 1

cap = cv2.VideoCapture(0)

# --- FULL SCREEN WINDOW SETUP ---
# --- WINDOW SETUP ---
window_name = 'Sign Language Sentence Builder'
cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE) # Force 1:1 pixel mapping (Match Data Collector)

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    
    # Use actual frame size (Do NOT stretch)
    display_h, display_w, _ = frame.shape

    # --- COOLDOWN LOGIC ---
    if cooldown_counter > 0:
        cooldown_counter -= 1
        # Draw "LOCKED" Overlay
        cv2.rectangle(frame, (0, 0), (display_w, display_h), (0, 100, 0), -1)
        cv2.putText(frame,f"LOCKED: {last_added}",(int(display_w/4), int(display_h/2)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 5)
        
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27: break
        continue # Skip processing during cooldown

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    predicted_char = "..."
    display_char = "..."

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            row = []
            for lm in hand_landmarks.landmark:
                row.extend([lm.x, lm.y])

            # --- STATIC HANDLING (New Accurate Mode) ---
            # Input shape for static LSTM model is (1, 1, 42)
            try:
                from preprocess_landmarks import normalize_landmarks
                normalized_row = normalize_landmarks(row)
            except ImportError:
                print("⚠️ Missing preprocess_landmarks.py! Accuracy will be poor.")
                normalized_row = row
                
            input_data = np.array(normalized_row).reshape(1, 1, 42)
            prediction = model.predict(input_data, verbose=0)
            
            if np.max(prediction) > CONFIDENCE_THRESHOLD:
                predicted_char = label_encoder.inverse_transform([np.argmax(prediction)])[0]

            # --- SHARED SENTENCE LOGIC ---
            if predicted_char != "...":
                # Convert to Malayalam for Display
                # ALWAYS try to map english code (e.g. 'a') -> Malayalam char (e.g. 'അ')
                display_char = malayalam_map.get(predicted_char.lower(), predicted_char)

                if predicted_char == current_sign:
                    count += 1
                else:
                    current_sign = predicted_char
                    count = 0
                
                # ACTION ON CONFIRMATION (STRICT HOLD)
                if count >= STABILITY_FRAMES:
                    if predicted_char != "nothing" and predicted_char != "del" and predicted_char != "space":
                         # 1. ADD TO SENTENCE
                         sentence += display_char
                         
                         # 2. SPEAK
                         speak_full_sentence(display_char)
                         
                         # 3. TRIGGER COOLDOWN
                         last_added = display_char
                         cooldown_counter = COOLDOWN_FRAMES
                         count = 0
                         sequence_buffer = [] # Reset buffer to avoid spillover
                         current_sign = ""
                    elif predicted_char == "space":
                         sentence += " "
                         cooldown_counter = COOLDOWN_FRAMES
                         count = 0
                    elif predicted_char == "del":
                         sentence = sentence[:-1]
                         cooldown_counter = COOLDOWN_FRAMES
                         count = 0
            else:
                current_sign = ""
                count = 0
    else:
        pass

    # --- UI RENDERING ---
    # Box 1: Letter Detection (Top Left)
    cv2.rectangle(frame, (0, 0), (450, 150), (50, 50, 50), -1)
    
    # Show Candidate Letter (Current Prediction)
    candidate_text = f"CANDIDATE: {display_char}"
    cv2.putText(frame, candidate_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    # Progress Bar
    if count > 0:
        bar_len = int((min(count, STABILITY_FRAMES) / STABILITY_FRAMES) * 350)
        cv2.rectangle(frame, (30, 100), (380, 120), (100, 100, 100), -1)
        cv2.rectangle(frame, (30, 100), (30 + bar_len, 120), (0, 255, 255), -1)
        
    # Bottom Bar (Full Width) - NOW SHOWS SENTENCE
    bar_height = int(display_h * 0.15) # 15% of screen height
    cv2.rectangle(frame, (0, display_h - bar_height), (display_w, display_h), (30, 30, 30), -1)
    
    display_text = f"SENTENCE: {sentence}"
    
    # Scale font based on resolution (Basic heuristic)
    font_scale = max(0.8, display_h / 500.0) 
    text_y = display_h - int(bar_height * 0.3)
    
    # ALWAYS use PIL for Malayalam rendering
    pil_font_size_sentence = int(display_h * 0.08)
    frame = put_text_pil(frame, display_text, (20, text_y - pil_font_size_sentence//2), pil_font_size_sentence, (0, 255, 0))

    cv2.imshow(window_name, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27: # 'q' or 'Esc' to quit
        break
    elif key == ord('c'):
        sentence = ""

cap.release()
cv2.destroyAllWindows()