import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

# --- CONFIGURATION ---
DATA_FILE = 'data.npy'
LABELS_FILE = 'labels.npy'

# Load Data
print("Loading data...")
try:
    data = np.load(DATA_FILE)
    labels = np.load(LABELS_FILE)
except FileNotFoundError:
    print("Error: Files not found! Run preprocess.py first.")
    exit()

# --- 1. PREPARE LABELS ---
label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)
with open('label_encoder.pickle', 'wb') as f:
    pickle.dump(label_encoder, f)

labels_categorical = to_categorical(labels_encoded)

# --- 2. RESHAPE FOR LSTM ---
# Reshape from (N, 42) to (N, 1, 42)
data = data.reshape(data.shape[0], 1, data.shape[1])
print(f"Data Reshaped for LSTM: {data.shape}")

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    data, labels_categorical, test_size=0.2, random_state=42)

# --- 3. BUILD MODEL ---
model = Sequential([
    # We use 'Input' to automatically detect the shape (1, 42)
    Input(shape=(1, data.shape[2])),

    LSTM(64, return_sequences=False),
    Dense(32, activation='relu'),
    Dense(len(label_encoder.classes_), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy',
              metrics=['accuracy'])

# --- 4. TRAIN ---
print("Starting Training...")
model.fit(X_train, y_train, epochs=50, validation_data=(X_test, y_test))

# --- 5. SAVE ---
model.save('sign_language_model.h5')
print("Success! Model saved as 'sign_language_model.h5'")
