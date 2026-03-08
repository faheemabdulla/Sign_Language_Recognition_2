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

# --- 2. SPLIT DATA ---
print(f"Data Shape for Dense Network: {data.shape}")
X_train, X_test, y_train, y_test = train_test_split(
    data, labels_categorical, test_size=0.15, random_state=42)

# --- 3. BUILD MODEL (Dense Network) ---
model = Sequential([
    Input(shape=(42,)),
    Dense(256, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),
    Dense(128, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.2),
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