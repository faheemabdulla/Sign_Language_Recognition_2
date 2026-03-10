"""
collect_data_word_lstm.py
Collects 30-frame sequences per word sign for LSTM training.
Works for both STATIC (yes, no, thanks) and DYNAMIC (hello, iloveyou) signs.
"""
import cv2
import numpy as np
import os
import time
from preprocess_landmarks import normalize_landmarks

# ── Config ────────────────────────────────────────────────────────────
ACTIONS         = ['hello', 'thanks', 'iloveyou', 'nothing', 'yes', 'no']
SEQUENCES       = 100   # sequences per word  (each = 30 frames of motion)
SEQUENCE_LENGTH = 30    # frames per sequence
DATA_DIR        = 'word_lstm_data'
os.makedirs(DATA_DIR, exist_ok=True)

# ── MediaPipe ─────────────────────────────────────────────────────────
import mediapipe as mp
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5,
                        min_tracking_confidence=0.5)

def extract_keypoints(frame):
    """Return normalized 42-float landmark array, or zeros if no hand found."""
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    if results.multi_hand_landmarks:
        lm = results.multi_hand_landmarks[0]
        row = []
        for pt in lm.landmark:
            row.extend([pt.x, pt.y])
        annotated = frame.copy()
        mp_drawing.draw_landmarks(annotated, lm, mp_hands.HAND_CONNECTIONS)
        return normalize_landmarks(row), annotated
    return np.zeros(42).tolist(), frame.copy()

def sequences_collected(action):
    """Count how many complete sequences already saved for this action."""
    path = os.path.join(DATA_DIR, action)
    if not os.path.isdir(path):
        return 0
    return len([f for f in os.listdir(path) if f.endswith('.npy')])

# ── Main ──────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
print("\n=== LSTM WORD DATA COLLECTOR ===")
print(f"Will collect {SEQUENCES} sequences × {SEQUENCE_LENGTH} frames per word.")
print("For DYNAMIC signs (hello, iloveyou) — perform the full gesture each time.")
print("For STATIC signs (yes, no, thanks, nothing) — just hold the pose steady.\n")

for action in ACTIONS:
    done = sequences_collected(action)
    if done >= SEQUENCES:
        print(f"✅ '{action}' already has {done} sequences — skipping.")
        continue

    os.makedirs(os.path.join(DATA_DIR, action), exist_ok=True)
    remaining = SEQUENCES - done
    print(f"\n── Next: '{action}' ({remaining} sequences to collect) ──")

    # Wait for user to get ready
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, f"Sign: '{action.upper()}'", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.putText(frame, "Get ready... PRESS 'S' to start", (20, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Collected so far: {done}/{SEQUENCES}", (20, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        cv2.imshow('LSTM Data Collector', frame)
        if cv2.waitKey(10) & 0xFF == ord('s'):
            break

    # Collect sequences
    seq_idx = done
    while seq_idx < SEQUENCES:
        sequence_frames = []

        for frame_num in range(SEQUENCE_LENGTH):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            keypoints, annotated = extract_keypoints(frame)
            sequence_frames.append(keypoints)

            # UI feedback
            progress = int((frame_num / SEQUENCE_LENGTH) * 200)
            cv2.rectangle(annotated, (20, 430), (20 + progress, 450), (0, 255, 100), -1)
            cv2.putText(annotated, f"'{action}' — seq {seq_idx + 1}/{SEQUENCES}",
                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 80, 255), 3)
            cv2.putText(annotated, f"Frame: {frame_num + 1}/{SEQUENCE_LENGTH}",
                        (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow('LSTM Data Collector', annotated)
            cv2.waitKey(1)

        # Save sequence as (30, 42) array
        arr = np.array(sequence_frames)  # shape: (30, 42)
        save_path = os.path.join(DATA_DIR, action, f"{seq_idx}.npy")
        np.save(save_path, arr)
        seq_idx += 1

        # Brief pause between sequences
        time.sleep(0.15)

    print(f"✅ '{action}' complete — {SEQUENCES} sequences saved.")

cap.release()
cv2.destroyAllWindows()
hands.close()
print("\n🎉 All data collected! Now run: python train_model_word_lstm.py")
