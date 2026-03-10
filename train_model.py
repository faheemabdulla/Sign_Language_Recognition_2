import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, GaussianNoise
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import pickle

# --- CONFIGURATION ---
DATA_FILE   = 'data.npy'
LABELS_FILE = 'labels.npy'

# Load Data
print("Loading data...")
try:
    data   = np.load(DATA_FILE)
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
num_classes = len(label_encoder.classes_)
print(f"Classes ({num_classes}): {list(label_encoder.classes_)}")

# --- 2. SPLIT DATA ---
print(f"Data shape: {data.shape}")
X_train, X_test, y_train, y_test = train_test_split(
    data, labels_categorical, test_size=0.15, random_state=42, stratify=labels_encoded)

# --- 3. CLASS WEIGHTS (helps with hard-to-distinguish letters like I/J, M/N, R/U/V) ---
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels_encoded),
    y=labels_encoded
)
class_weights = dict(enumerate(class_weights_array))

# --- 4. BUILD MODEL (Deeper Dense + GaussianNoise for robustness) ---
# GaussianNoise acts as data augmentation — the model learns to handle
# slightly imperfect landmark coordinates from real webcam feeds.
model = Sequential([
    Input(shape=(42,)),
    GaussianNoise(0.02),                          # simulates real-world coordinate jitter

    Dense(512, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.4),

    Dense(256, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),

    Dense(128, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.2),

    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# --- 5. TRAIN ---
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
]

print("Starting Training...")
model.fit(
    X_train, y_train,
    epochs=80,
    validation_data=(X_test, y_test),
    class_weight=class_weights,
    callbacks=callbacks,
    batch_size=256,
)

# --- 6. SAVE ---
model.save('sign_language_model.h5')
print("Success! Model saved as 'sign_language_model.h5'")