import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input

# 1. UPDATED ACTIONS LIST
# Ensure the order matches what you will use in your builder script!
actions = np.array(['hello', 'thanks', 'iloveyou', 'nothing', 'yes', 'no'])
DATA_PATH = 'Word_Data'
sequence_length = 30

label_map = {label:num for num, label in enumerate(actions)}
sequences, labels = [], []

# 2. LOAD ALL DATA (Including new folders)
for action in actions:
    for sequence in range(30):
        window = []
        for frame_num in range(sequence_length):
            res = np.load(os.path.join(DATA_PATH, action, str(sequence), f"{frame_num}.npy"))
            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences)
y = to_categorical(labels).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05)

# 3. BUILD UPDATED MODEL
model = Sequential([
    Input(shape=(30, 63)), 
    LSTM(64, return_sequences=True, activation='relu'),
    LSTM(128, return_sequences=False, activation='relu'),
    Dense(64, activation='relu'),
    Dropout(0.2), 
    Dense(32, activation='relu'),
    # This last layer MUST be 6 (len(actions))
    Dense(len(actions), activation='softmax') 
])

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 4. TRAIN
# I increased epochs slightly because the model has more to learn now
model.fit(X_train, y_train, epochs=150)

# 5. SAVE NEW BRAIN
model.save('word_model.h5')
print("Training Complete! The model now understands 6 words.")