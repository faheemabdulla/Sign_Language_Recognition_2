import os
import cv2
import mediapipe as mp
import numpy as np
from preprocess_landmarks import normalize_landmarks
import concurrent.futures

# --- CONFIGURATION ---
DATA_DIR = './asl_alphabet_train/asl_alphabet_train'

# MediaPipe hands object (per process)
mp_hands = None
hands = None

def init_worker():
    global mp_hands, hands
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

def process_image(img_path_tuple):
    class_dir, img_full_path = img_path_tuple
    img = cv2.imread(img_full_path)
    if img is None:
        return None
    
    h, w, _ = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    results = hands.process(img_rgb)
    if getattr(results, 'multi_hand_landmarks', None):
        for hand_landmarks in results.multi_hand_landmarks:
            row = []
            for lm in hand_landmarks.landmark:
                row.extend([lm.x, lm.y])
            # Normalize coordinates
            row_normalized = normalize_landmarks(row)
            return (row_normalized, class_dir)
    return None

def main():
    print("Starting Multi-Core Data Preprocessing...")
    
    tasks = []
    for class_dir in os.listdir(DATA_DIR):
        path = os.path.join(DATA_DIR, class_dir)
        if not os.path.isdir(path):
            continue
        for img_name in os.listdir(path):
            tasks.append((class_dir, os.path.join(path, img_name)))
            
    print(f"Total images to process: {len(tasks)}")
    
    data = []
    labels = []
    
    # Process in parallel using all available cores
    max_workers = os.cpu_count() or 4
    print(f"Using {max_workers} worker processes...")
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, initializer=init_worker) as executor:
        for idx, result in enumerate(executor.map(process_image, tasks, chunksize=100)):
            if result is not None:
                data.append(result[0])
                labels.append(result[1])
            if (idx + 1) % 5000 == 0:
                print(f"Processed {idx + 1} / {len(tasks)} images...")
                
    data = np.array(data)
    labels = np.array(labels)
    
    print(f"Processed successfully! Final Data Shape: {data.shape}")
    np.save('data.npy', data)
    np.save('labels.npy', labels)
    print("Files 'data.npy' and 'labels.npy' created.")

if __name__ == '__main__':
    # Fix for multiprocessing in Windows
    import multiprocessing
    multiprocessing.freeze_support()
    main()
