import cv2
import mediapipe as mp
import numpy as np
import os
import time

# --- CONFIGURATION (STATIC) ---
DATA_FILE = 'malayalam_static_data.npy'
LABELS_FILE = 'malayalam_static_labels.npy'
SAMPLES_PER_CLASS = 100 # We need more samples since it's just 1 frame each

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
            loaded_data = np.load(DATA_FILE)
            loaded_labels = np.load(LABELS_FILE)
            
            # Check shape compatibility (Static = No sequence dim)
            if len(loaded_data.shape) == 3: # (N, 30, 42) -> Bad
                 print("⚠️  Found old SEQUENCE data. Starting FRESH for STATIC data.")
            else:
                data = list(loaded_data)
                labels = list(loaded_labels)
                print(f"Loaded existing STATIC data: {len(labels)} samples.")
        except Exception as e:
             print(f"Error loading files: {e}. Starting fresh.")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ ERROR: Could not open webcam.")
        print("Please make sure no other applications (like the SignBridge main app) are using the camera.")
        return
    while True:
        class_name = input("\nEnter sign name (e.g. 'a', 'aa', 'i') or 'q' to quit: ").strip()
        if class_name.lower() == 'q':
            break

        print(f"\n--- RECORDING STATIC POSE: {class_name} ---")
        print(f"We will capture {SAMPLES_PER_CLASS} frames.")
        print("1. Hold the sign steady.")
        print("2. Move your hand slightly (position, rotation) to add variety.")
        print("Press 'S' to start capturing.")

        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, f"Sign: {class_name} | Press 'S' to Capture", (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('Collector (Static)', frame)
            if cv2.waitKey(1) & 0xFF == ord('s'):
                break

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
                        normalized_row = row # Fallback if missing
                        
                    data.append(normalized_row)
                    labels.append(class_name)
                    counter += 1
            
            cv2.putText(frame, f"Collected: {counter}/{SAMPLES_PER_CLASS}", (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow('Collector (Static)', frame)
            cv2.waitKey(1)

        print(f"Captured {SAMPLES_PER_CLASS} samples for '{class_name}'.")
        
        # Save immediately
        np.save(DATA_FILE, np.array(data))
        np.save(LABELS_FILE, np.array(labels))
        print("Saved successfully!")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    collect_data()
