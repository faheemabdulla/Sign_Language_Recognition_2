import cv2 as cv
import mediapipe as mp
import csv
import os

# Initialize Mediapipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands()

# Create dataset folder
dataset_path = "hand_landmarks"
os.makedirs(dataset_path, exist_ok=True)

# Choose your sign label
label = "Thanks"
file_path = os.path.join(dataset_path, f"{label}.csv")

# Open CSV to write
with open(file_path, mode='w', newline='') as f:
    writer = csv.writer(f)
    
    cap = cv.VideoCapture(0)
    print("Press 's' to save landmarks for each frame, 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv.flip(frame, 1)
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Extract landmarks
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y])  # normalized coordinates
                # Show on console or save on 's'
        
        cv.imshow("Hand Tracking", frame)
        key = cv.waitKey(1) & 0xFF

        if key == ord('s'):
            if results.multi_hand_landmarks:
                writer.writerow(landmarks)
                print("Saved one frame of landmarks!")

        if key == ord('q'):
            break

    cap.release()
    cv.destroyAllWindows()
