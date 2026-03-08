import numpy as np
from preprocess_landmarks import normalize_landmarks

print("Loading raw dataset...")
data = np.load('data.npy')

print("Normalizing dataset...")
normalized_data = []
count = 0
for row in data:
    normalized_data.append(normalize_landmarks(row))
    count += 1
    if count % 10000 == 0:
        print(f"Processed {count} records...")

normalized_data = np.array(normalized_data)
np.save('data_normalized.npy', normalized_data)
print(f"Finished saving data_normalized.npy. Total size: {normalized_data.shape}")
