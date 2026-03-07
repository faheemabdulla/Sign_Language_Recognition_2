import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from sklearn.model_selection import train_test_split

import os

# --- 1. CONFIGURATION ---
DATA_FILE = 'word_static_data.npy'
LABELS_FILE = 'word_static_labels.npy'
ACTIONS = ['hello', 'thanks', 'iloveyou', 'nothing', 'yes', 'no']

# --- 2. LOAD & PREPARE DATA ---
print("Loading static word dataset...")
if not os.path.exists(DATA_FILE) or not os.path.exists(LABELS_FILE):
    print(f"❌ Error: {DATA_FILE} or {LABELS_FILE} not found.")
    print("Run `python collect_data_word_static.py` first.")
    exit()

X = np.load(DATA_FILE)
y_strings = np.load(LABELS_FILE)

print(f"Dataset Size: {len(X)} samples")

# Map string labels to numbers manually to guarantee order matches sentence_builder
label_map = {label:num for num, label in enumerate(ACTIONS)}

# Filter out any labels that might not be in our explicit ACTIONS array
valid_indices = [i for i, label in enumerate(y_strings) if label in label_map]
X = X[valid_indices]
y_strings = y_strings[valid_indices]

# Convert strings to integers, then to one-hot encoding
labels = np.array([label_map[label] for label in y_strings])
y = tf.keras.utils.to_categorical(labels, num_classes=len(ACTIONS)).astype(int)

# Split into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# --- 3. BUILD STATIC MODEL (Fast & Simple) ---
print("\nBuilding Static Neural Network...")
model = Sequential([
    # Input is explicitly 1 single frame of 42 coordinates
    Input(shape=(42,)), 
    
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(64, activation='relu'),
    
    # Output must be 6 classes
    Dense(len(ACTIONS), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# --- 4. TRAIN MODEL (Takes seconds) ---
print("\nTraining Model...")
model.fit(X_train, y_train, epochs=80, batch_size=32, validation_data=(X_test, y_test))

# --- 5. SAVE ---
model.save('word_static_model.h5')
print("\n🎉 Training Complete & Saved as 'word_static_model.h5' 🎉")
