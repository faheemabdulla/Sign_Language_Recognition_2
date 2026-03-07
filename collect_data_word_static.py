import cv2
import mediapipe as mp
import numpy as np
import os
import time

# --- CONFIGURATION (STATIC WORDS) ---
DATA_FILE = 'word_static_data.npy'
LABELS_FILE = 'word_static_labels.npy'
SAMPLES_PER_CLASS = 150 # Taking 150 quick snapshots per word
ACTIONS = ['hello', 'thanks', 'iloveyou', 'nothing', 'yes', 'no']

# --- SETUP MEDIAPIPE ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

def collect_data():
    data = []
    labels = []
    
    # Load existing data
    if os.path.exists(DATA_FILE) and os.path.exists(LABELS_FILE):
        try:
            data = list(np.load(DATA_FILE))
            labels = list(np.load(LABELS_FILE))
            print(f"Loaded existing STATIC WORD data: {len(labels)} samples.")
        except Exception as e:
             print(f"Error loading files: {e}. Starting fresh.")
    else:
        print("Starting fresh dataset for Word Recognition.")
             
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ ERROR: Could not open webcam.")
        return
        
    print(f"\n--- FAST WORD DATA COLLECTION ---")
    print(f"We need to collect {SAMPLES_PER_CLASS} instant photos for each of these words: {ACTIONS}")

    for class_name in ACTIONS:
        
        # Check if we already have data for this class
        if labels.count(class_name) >= SAMPLES_PER_CLASS:
            print(f"✅ Skipping '{class_name}' - Already have {labels.count(class_name)} samples.")
            continue
            
        print(f"\n--- NEXT UP: '{class_name}' ---")
        print("1. Please prepare to hold the static pose for this word.")
        print("2. When recording starts, slightly tilt your hand or adjust distance to add variety.")
        
        # Wait loop
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, f"Word: '{class_name}'", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, "HOLD POSE. PRESS 'S' TO CAPTURE", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('Collector (Static Words)', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('s'):
                break

        # Recording loop
        counter = 0
        while counter < SAMPLES_PER_CLASS:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    row = []
                    for lm in hand_landmarks.landmark:
                        row.extend([lm.x, lm.y])
                    
                    try:
                        from preprocess_landmarks import normalize_landmarks
                        normalized_row = normalize_landmarks(row)
                    except ImportError:
                        print("Warning: preprocess_landmarks not found. Tracking RAW data.")
                        normalized_row = row 
                        
                    data.append(normalized_row)
                    labels.append(class_name)
                    counter += 1
            
            cv2.putText(frame, f"Recording '{class_name}'", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(frame, f"Samples: {counter}/{SAMPLES_PER_CLASS}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow('Collector (Static Words)', frame)
            cv2.waitKey(1) # Record as fast as camera allows

        print(f"✅ Captured '{class_name}'. Saving dataset...")
        
        # Save after every word so progress isn't lost
        np.save(DATA_FILE, np.array(data))
        np.save(LABELS_FILE, np.array(labels))

    cap.release()
    cv2.destroyAllWindows()
    print("\n🎉 ALL WORS RECORDED SUCCESSFULLY! 🎉")
    print("You can now run `python train_model_word_static.py`")

if __name__ == "__main__":
    collect_data()
