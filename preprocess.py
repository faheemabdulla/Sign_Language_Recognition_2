import os
import cv2
import mediapipe as mp
import numpy as np
import pickle

# --- CONFIGURATION ---
# ERROR PREVENTION: Double check your path from the previous step!
DATA_DIR = './asl_alphabet_train/asl_alphabet_train' 

# --- SETUP MEDIAPIPE ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

data = []
labels = []

print("Starting Full Data Preprocessing... WARNING: This will take a long time!")

# --- LOOP THROUGH FOLDERS ---
for class_dir in os.listdir(DATA_DIR):
    path = os.path.join(DATA_DIR, class_dir)
    if not os.path.isdir(path):
        continue

    print(f"Processing Class: {class_dir}")
    
    # Counter just to show progress, but we won't stop early
    count = 0 
    
    for img_path in os.listdir(path):
        img_full_path = os.path.join(path, img_path)
        img = cv2.imread(img_full_path)
        if img is None:
            continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        results = hands.process(img_rgb)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                row = []
                for lm in hand_landmarks.landmark:
                    row.append(lm.x)
                    row.append(lm.y)
                
                data.append(row)
                labels.append(class_dir)
                count += 1
                
        # Optional: Uncomment the next 2 lines if 3000 images takes too long (e.g. limit to 1000)
        # if count >= 1000: 
        #    break

    print(f" -> Finished {class_dir}: {count} images processed.")

# --- SAVE DATA ---
data = np.array(data)
labels = np.array(labels)

print(f"Processed successfully! Final Data Shape: {data.shape}")

np.save('data.npy', data)
np.save('labels.npy', labels)

print("Files 'data.npy' and 'labels.npy' created.")