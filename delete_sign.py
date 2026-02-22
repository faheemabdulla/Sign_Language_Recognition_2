import numpy as np
import os
import argparse

DATA_FILE = 'malayalam_static_data.npy'
LABELS_FILE = 'malayalam_static_labels.npy'

def delete_sign(sign_to_delete):
    if not os.path.exists(DATA_FILE) or not os.path.exists(LABELS_FILE):
        print(f"Error: {DATA_FILE} or {LABELS_FILE} not found.")
        return

    try:
        data = np.load(DATA_FILE)
        labels = np.load(LABELS_FILE)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Find the indices where the label does NOT match the sign we want to delete
    indices_to_keep = np.where(labels != sign_to_delete)[0]

    # Check if anything will actually be deleted
    num_deleted = len(labels) - len(indices_to_keep)
    
    if num_deleted == 0:
        print(f"No samples found for sign: '{sign_to_delete}'.")
        print(f"Current signs in dataset: {np.unique(labels)}")
        return

    # Keep only the desired rows
    new_data = data[indices_to_keep]
    new_labels = labels[indices_to_keep]

    # Overwrite the old files
    np.save(DATA_FILE, new_data)
    np.save(LABELS_FILE, new_labels)

    print(f"✅ Successfully deleted {num_deleted} samples for sign '{sign_to_delete}'.")
    print(f"Current total samples: {len(new_labels)}")
    print(f"Current signs in dataset: {np.unique(new_labels)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Delete a specific sign from the recorded static dataset.")
    parser.add_argument("sign", type=str, help="The name of the sign to delete (e.g., 'a', 'nothing')")
    args = parser.parse_args()
    
    delete_sign(args.sign)
