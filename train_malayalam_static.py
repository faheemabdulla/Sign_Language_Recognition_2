import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle
import os

MODEL_NAME = 'malayalam_static_model.h5'
LABEL_ENCODER_NAME = 'malayalam_static_label_encoder.pickle'
DATA_FILE = 'malayalam_static_data.npy'
LABELS_FILE = 'malayalam_static_labels.npy'

# 1. LOAD DATA
if not os.path.exists(DATA_FILE):
    print("Data not found! Run collect_data_static.py first.")
    exit()

data = np.load(DATA_FILE)
labels = np.load(LABELS_FILE)

print(f"Loaded Data Shape: {data.shape}") # Should be (N, 42)

# 2. ENCODE LABELS
label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)
labels_categorical = to_categorical(labels_encoded)

with open(LABEL_ENCODER_NAME, 'wb') as f:
    pickle.dump(label_encoder, f)

# 3. SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    data, labels_categorical, test_size=0.2, random_state=42)

# 4. BUILD MODEL (Standard Dense Network for Static Data)
# Since this is static data, we do NOT use LSTM or TimeSteps.
# We feed the 42 features directly into Dense layers.
model = Sequential([
    Input(shape=(42,)),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(len(label_encoder.classes_), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# 5. TRAIN
model.fit(X_train, y_train, epochs=80, batch_size=32, validation_data=(X_test, y_test))

# 6. SAVE
model.save(MODEL_NAME)
print(f"Static Dense Model trained and saved as {MODEL_NAME}")
