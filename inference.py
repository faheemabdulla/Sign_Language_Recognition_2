import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle

# --- CONFIGURATION ---
MODEL_PATH = 'sign_language_model.h5'
LABEL_ENCODER_PATH = 'label_encoder.pickle'

# --- LOAD RESOURCES ---
print("Loading model and labels...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(LABEL_ENCODER_PATH, 'rb') as f:
    label_encoder = pickle.load(f)

# --- SETUP MEDIAPIPE ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1, min_detection_confidence=0.5)

# --- SETUP WEBCAM ---
cap = cv2.VideoCapture(0)  # Try 0, if it fails try 1

print("Starting Webcam... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame for natural viewing (mirror effect)
    frame = cv2.flip(frame, 1)

    # Convert to RGB for MediaPipe
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw the skeleton on the hand
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract the 42 coordinates (x, y)
            row = []
            for lm in hand_landmarks.landmark:
                # Model was trained on unmirrored right hands, so un-flip x-coordinates
                row.append(1.0 - lm.x)
                row.append(lm.y)

            # Convert to numpy array and reshape for LSTM
            # Shape needed: (1, 1, 42)
            input_data = np.array(row).reshape(1, 1, 42)

            # --- PREDICT ---
            prediction = model.predict(input_data, verbose=0)
            class_index = np.argmax(prediction)
            class_name = label_encoder.inverse_transform([class_index])[0]
            confidence = np.max(prediction)

            # Display the result
            cv2.putText(frame, f"Sign: {class_name} ({confidence*100:.1f}%)", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # Show the video
    cv2.imshow('Sign Language Recognizer', frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
