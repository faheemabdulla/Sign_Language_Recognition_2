import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, BatchNormalization

# 1. ACTIONS LIST
actions = np.array(['hello', 'thanks', 'iloveyou', 'nothing', 'yes', 'no'])
DATA_PATH = 'Word_Data'
sequence_length = 30

label_map = {label:num for num, label in enumerate(actions)}
sequences, labels = [], []

# 2. LOAD DATA
print("Loading data...")
for action in actions:
    for sequence in range(30):
        window = []
        for frame_num in range(sequence_length):
            file_path = os.path.join(DATA_PATH, action, str(sequence), f"{frame_num}.npy")
            res = np.load(file_path)
            
            # Safety check: Ensure we only take the first 42 features if the file has 63
            if res.shape[0] > 42:
                res = res[:42]
            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences)
y = to_categorical(labels).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1)

# 3. BUILD UPDATED MODEL (Configured for 42 features)
model = Sequential([
    # Input(shape=(Time_Steps, Features)) -> (30 frames, 42 coordinates)
    Input(shape=(30, 42)), 
    
    LSTM(64, return_sequences=True, activation='tanh'),
    BatchNormalization(),
    LSTM(128, return_sequences=False, activation='tanh'),
    BatchNormalization(),
    
    Dense(64, activation='relu'),
    Dropout(0.3), 
    Dense(32, activation='relu'),
    Dense(len(actions), activation='softmax') 
])



model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 4. TRAIN
print("Starting Training...")
model.fit(X_train, y_train, epochs=120, batch_size=32, validation_data=(X_test, y_test))

# 5. SAVE
model.save('word_model.h5')
print("Training Complete! The model now understands 6 words in 2D.")