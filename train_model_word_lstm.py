"""
train_model_word_lstm.py
Trains an LSTM model on 30-frame hand landmark sequences for 6-word recognition.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
import os

# ── Config ────────────────────────────────────────────────────────────
ACTIONS         = ['hello', 'thanks', 'iloveyou', 'nothing', 'yes', 'no']
SEQUENCE_LENGTH = 30
DATA_DIR        = 'word_lstm_data'

# ── Load sequences ─────────────────────────────────────────────────────
print("Loading sequences...")
X, y = [], []

for label_idx, action in enumerate(ACTIONS):
    action_dir = os.path.join(DATA_DIR, action)
    if not os.path.isdir(action_dir):
        print(f"⚠️  No data found for '{action}' — run collect_data_word_lstm.py first.")
        continue
    files = sorted([f for f in os.listdir(action_dir) if f.endswith('.npy')])
    for fname in files:
        seq = np.load(os.path.join(action_dir, fname))
        if seq.shape == (SEQUENCE_LENGTH, 42):
            X.append(seq)
            y.append(label_idx)

X = np.array(X, dtype=np.float32)   # shape: (N, 30, 42)
y = to_categorical(np.array(y), num_classes=len(ACTIONS))

print(f"Loaded {len(X)} sequences | Shape: {X.shape}")

if len(X) == 0:
    print("❌ No data loaded. Run collect_data_word_lstm.py first.")
    exit()

# ── Split ─────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=np.argmax(y, axis=1))

# ── Model ─────────────────────────────────────────────────────────────
# LSTM is the RIGHT architecture here because word signs are temporal sequences:
# - "hello" = wave motion across ~30 frames
# - "iloveyou" = finger extension motion
# - "yes/no/thanks/nothing" = static — same frame repeated → LSTM learns this too
model = Sequential([
    Input(shape=(SEQUENCE_LENGTH, 42)),
    tf.keras.layers.GaussianNoise(0.03),   # simulates real-world jitter in landmarks

    LSTM(128, return_sequences=True),
    Dropout(0.3),

    LSTM(64, return_sequences=False),
    Dropout(0.3),

    Dense(64, activation='relu'),
    Dropout(0.2),

    Dense(len(ACTIONS), activation='softmax'),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy'],
)

model.summary()

# ── Train ─────────────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6),
]

print("\nTraining LSTM model...")
model.fit(
    X_train, y_train,
    epochs=150,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=callbacks,
)

# ── Save ──────────────────────────────────────────────────────────────
model.save('word_lstm_model.h5')
print("\n✅ Saved as 'word_lstm_model.h5'")
print("Update server.py to load word_lstm_model.h5 and use the 30-frame buffer.")
