import cv2 as cv
import mediapipe as mp
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import numpy as np
# Load CSV data
hello = pd.read_csv('hand_landmarks/Hello.csv', header=None)
thanks = pd.read_csv('hand_landmarks/Thanks.csv', header=None)

# Add label column
hello['label'] = 'Hello'
thanks['label'] = 'Thanks'

# Combine datasets
data = pd.concat([hello, thanks], ignore_index=True)

# Split features and labels
X = data.iloc[:, :-1].values   # landmarks
y = data['label'].values

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)  # Hello=0, Thanks=1

# Train the model
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)
print("Model trained successfully!")
# Initialize Mediapipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands()

cap = cv.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv.flip(frame, 1)
    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw landmarks on hand
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract landmarks for prediction
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y])

            # Predict sign
            prediction = model.predict([landmarks])
            sign_name = le.inverse_transform(prediction)[0]

            # Show prediction on webcam feed
            cv.putText(frame, sign_name, (50,50), cv.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv.imshow("Sign Recognition", frame)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
