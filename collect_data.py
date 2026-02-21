import cv2
import mediapipe as mp
import numpy as np
import os
import time

# --- CONFIGURATION for SEQUENCES ---
DATA_FILE = 'malayalam_data.npy'
LABELS_FILE = 'malayalam_labels.npy'
SEQUENCE_LENGTH = 60  # Increased to 60 frames (2 seconds) for moving signs
SEQUENCES_PER_CLASS = 30  # Number of videos to record per sign

# --- SETUP MEDIAPIPE ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

def collect_data():
    data = []
    labels = []
    
    # Check if existing data matches new config
    if os.path.exists(DATA_FILE) and os.path.exists(LABELS_FILE):
        try:
            loaded_data = np.load(DATA_FILE)
            loaded_labels = np.load(LABELS_FILE)
            
            # Check shape compatibility
            if loaded_data.shape[1] != SEQUENCE_LENGTH:
                print(f"⚠️  Existing data has {loaded_data.shape[1]} frames per sequence.")
                print(f"⚠️  New configuration is {SEQUENCE_LENGTH} frames.")
                print("⚠️  ARCHIVING old data to avoid shape mismatch.")
                os.rename(DATA_FILE, f"{DATA_FILE}.old_{int(time.time())}")
                os.rename(LABELS_FILE, f"{LABELS_FILE}.old_{int(time.time())}")
                print("✅  Started fresh dataset (Old data renamed).")
            else:
                data = list(loaded_data)
                labels = list(loaded_labels)
                print(f"Loaded existing data: {len(labels)} sequences.")
        except Exception as e:
             print(f"Error loading files: {e}. Starting fresh.")
    
    cap = cv2.VideoCapture(0)

    while True:
        class_name = input("\nEnter sign name (e.g. 'Ka', 'Circle') or 'q' to quit: ").strip()
        if class_name.lower() == 'q':
            break

        print(f"\n--- RECORDING {class_name} ---")
        print(f"We will record {SEQUENCES_PER_CLASS} sequences.")
        print(f"Each sequence is {SEQUENCE_LENGTH} frames long (~2 seconds).")
        print("Press 'S' to start recording the batch.")

        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, f"Sign: {class_name} | Press 'S' to Start Batch", (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('Data Collector', frame)
            if cv2.waitKey(1) & 0xFF == ord('s'):
                break

        for sequence_idx in range(SEQUENCES_PER_CLASS):
            sequence_data = [] # List to hold frames
            
            print(f"Recording Sequence {sequence_idx + 1}/{SEQUENCES_PER_CLASS}")
            
            # Countdown before each sequence (5 seconds)
            # Countdown before each sequence (2 seconds)
            start_time = time.time()
            while time.time() - start_time < 2:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)
                
                # Calculate time left
                time_left = int(2 - (time.time() - start_time)) + 1
                
                cv2.putText(frame, f"Start in {time_left}", (250, 250), 
                            cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 5)
                cv2.putText(frame, "GET READY...", (200, 350), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                # Show frame
                cv2.imshow('Data Collector', frame)
                cv2.waitKey(1)  # 1ms delay to keep window responsive

            # Record the 30 frames
            frame_num = 0
            while frame_num < SEQUENCE_LENGTH:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)

                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(img_rgb)
                
                # If hand detected, add landmarks. If not, add zeros (padding)
                row = []
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                        for lm in hand_landmarks.landmark:
                            row.append(lm.x)
                            row.append(lm.y)
                
                # If no hand found, fill with zeros
                if len(row) == 0:
                    row = [0] * 42

                sequence_data.append(row)
                frame_num += 1

                cv2.putText(frame, f"Rec: {class_name} {sequence_idx+1}/{SEQUENCES_PER_CLASS}", (20, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.imshow('Data Collector', frame)
                cv2.waitKey(1)
            
            data.append(sequence_data)
            labels.append(class_name)

    cap.release()
    cv2.destroyAllWindows()

    if data:
        print(f"\nFinal Data Shape: {np.array(data).shape}") # Should be (N, 30, 42)
        print(f"Final Labels Shape: {np.array(labels).shape}")
        np.save(DATA_FILE, np.array(data))
        np.save(LABELS_FILE, np.array(labels))
        print("Saved successfully!")

if __name__ == "__main__":
    collect_data()
