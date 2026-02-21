import numpy as np
import os

DATA_FILE = 'malayalam_data.npy'
LABELS_FILE = 'malayalam_labels.npy'

if not os.path.exists(DATA_FILE):
    print(f"Error: {DATA_FILE} not found.")
    exit()

data = np.load(DATA_FILE)
labels = np.load(LABELS_FILE)

print(f"Data Shape: {data.shape}")
print(f"Labels Shape: {labels.shape}")

unique, counts = np.unique(labels, return_counts=True)
print("\nClass Distribution:")
for u, c in zip(unique, counts):
    print(f"  {u}: {c}")

# Check for empty sequences (all zeros)
zero_sequences = 0
for seq in data:
    if np.all(seq == 0):
        zero_sequences += 1

print(f"\nZero-filled sequences (No hand detected): {zero_sequences}")

# Check for partially empty sequences
partial_zero = 0
for seq in data:
    if np.any(seq == 0) and not np.all(seq == 0):
         # Checking frame by frame
         frames_with_zeros = 0
         for frame in seq:
             if np.all(frame == 0):
                 frames_with_zeros += 1
         if frames_with_zeros > 0:
             partial_zero += 1

print(f"Sequences with some missing frames: {partial_zero}")
