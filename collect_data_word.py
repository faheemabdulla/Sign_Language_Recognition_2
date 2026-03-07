import cv2
import numpy as np
import os
import mediapipe as mp
import time

# --- CONFIGURATION ---
DATA_PATH = os.path.join('Word_Data') 
actions = np.array(['hello','thanks','iloveyou','nothing','yes','no']) 
no_sequences = 60    
sequence_length = 30 

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

for action in actions: 
    for sequence in range(no_sequences):
        os.makedirs(os.path.join(DATA_PATH, action, str(sequence)), exist_ok=True)

cap = cv2.VideoCapture(0)

for action in actions:
    # 2-second pause to prepare ONLY before a new word starts
    for i in range(2, 0, -1):
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, f'WAITING... STARTING {action} IN {i}', (100, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 4)
        cv2.imshow('Data Collection', frame)
        cv2.waitKey(1000)

    for sequence in range(no_sequences):
        for frame_num in range(sequence_length):
            ret, frame = cap.read()
            frame = cv2.flip(frame, 1)
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            
            landmarks = np.zeros(42)
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                row = []
                for lm in hand_landmarks.landmark:
                    row.extend([lm.x, lm.y])
                
                try:
                    from preprocess_landmarks import normalize_landmarks
                    normalized_row = normalize_landmarks(row)
                except ImportError:
                    print("⚠️ Missing preprocess_landmarks.py! Storing unnormalized data.")
                    normalized_row = row
                    
                landmarks = np.array(normalized_row).flatten()
            
            np.save(os.path.join(DATA_PATH, action, str(sequence), str(frame_num)), landmarks)
            cv2.putText(frame, f'RECORDING: {action} Video: {sequence}', (15,30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.imshow('Data Collection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()