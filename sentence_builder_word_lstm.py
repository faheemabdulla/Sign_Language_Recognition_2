"""
sentence_builder_word_lstm.py
Standalone test for the LSTM Word Signs model.
Run: python sentence_builder_word_lstm.py
"""
import collections
import threading
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import pyttsx3

from preprocess_landmarks import normalize_landmarks

# ── Config ────────────────────────────────────────────────────────────
ACTIONS         = ['hello', 'thanks', 'iloveyou', 'nothing', 'yes', 'no']
PRONUNCIATION   = {'hello':'Hello','thanks':'Thank you','iloveyou':'I love you',
                   'nothing':'','yes':'Yes','no':'No'}
SEQUENCE_LEN    = 30
CONFIDENCE_THR  = 0.90   # Raised: reject uncertain predictions
STABILITY       = 10     # frames of same prediction before committing
MIN_GAP         = 0.40   # top-1 must beat top-2 by at least this margin
COOLDOWN_FRAMES = 25     # after detecting a word, ignore N frames (clear transition)

# ── Load Model ─────────────────────────────────────────────────────────
try:
    model = load_model('word_lstm_model.h5')
    print("✅ LSTM model loaded (word_lstm_model.h5)")
except Exception:
    model = load_model('word_static_model.h5')
    SEQUENCE_LEN = 1
    print("⚠️  LSTM model not found — using static model (word_static_model.h5)")
    print("    Run: python collect_data_word_lstm.py  →  python train_model_word_lstm.py")

# ── MediaPipe ─────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5,
                        min_tracking_confidence=0.5)

# ── Speech ─────────────────────────────────────────────────────────────
speech_lock = threading.Lock()

def speak(text):
    if not text:
        return
    def _run():
        if speech_lock.acquire(blocking=False):
            try:
                e = pyttsx3.init()
                e.setProperty('rate', 150)
                e.say(text)
                e.runAndWait()
                e.stop()
            finally:
                speech_lock.release()
    threading.Thread(target=_run, daemon=True).start()

# ── State ──────────────────────────────────────────────────────────────
frame_buffer    = collections.deque(maxlen=SEQUENCE_LEN)
sentence        = []
current_sign    = ""
stability_count = 0
last_spoken     = ""
cooldown        = 0   # frames to skip after a detection

# ── Main Loop ──────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
print("\n=== LSTM WORD SIGN TESTER ===")
print("Signs: hello, thanks, iloveyou, yes, no  |  Q = quit  |  C = clear\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    # Extract keypoints (zeros if no hand)
    keypoints = np.zeros(42, dtype=np.float32)
    if results.multi_hand_landmarks:
        lm = results.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
        row = []
        for pt in lm.landmark:
            row.extend([pt.x, pt.y])
        keypoints = np.array(normalize_landmarks(row), dtype=np.float32)

    frame_buffer.append(keypoints)

    # ── Predict ──────────────────────────────────────────────────────
    predicted = "..."
    confidence = 0.0

    if SEQUENCE_LEN == 1:
        # Static fallback
        if results.multi_hand_landmarks:
            inp  = keypoints.reshape(1, 42)
            pred = model(inp, training=False).numpy()[0]
            confidence = float(np.max(pred))
            predicted  = ACTIONS[int(np.argmax(pred))]
    else:
        # LSTM — only predict when buffer is full
        if len(frame_buffer) == SEQUENCE_LEN:
            seq  = np.array(frame_buffer, dtype=np.float32).reshape(1, SEQUENCE_LEN, 42)
            pred = model(seq, training=False).numpy()[0]
            confidence = float(np.max(pred))
            predicted  = ACTIONS[int(np.argmax(pred))]

    # ── Stability logic ───────────────────────────────────────────────
    if cooldown > 0:
        cooldown -= 1
        predicted = "..."  # ignore predictions during cooldown

    elif confidence > CONFIDENCE_THR and predicted not in ("nothing", "..."):
        # Also check top-1 vs top-2 gap to reject borderline guesses
        sorted_pred = sorted(pred, reverse=True)
        gap = sorted_pred[0] - sorted_pred[1]

        if gap >= MIN_GAP:
            if predicted == current_sign:
                stability_count += 1
            else:
                current_sign    = predicted
                stability_count = 0

            if stability_count >= STABILITY and predicted != last_spoken:
                sentence.append(predicted)
                speak(PRONUNCIATION.get(predicted, predicted))
                last_spoken     = predicted
                stability_count = 0
                # KEY FIX: clear buffer + enter cooldown so transition frames
                # don't immediately trigger a false next prediction
                frame_buffer.clear()
                cooldown = COOLDOWN_FRAMES
        else:
            stability_count = 0  # gap too small — prediction not confident enough

    else:
        if predicted == "nothing":
            last_spoken = ""
        stability_count = 0

    # ── Draw UI ───────────────────────────────────────────────────────
    # Header bar
    bar_color = (30, 120, 230) if predicted not in ("...", "nothing") else (60, 60, 60)
    cv2.rectangle(frame, (0, 0), (640, 55), bar_color, -1)
    cv2.putText(frame, f"Sign: {predicted}  ({confidence*100:.0f}%)",
                (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Buffer fill bar
    filled = int((len(frame_buffer) / SEQUENCE_LEN) * 638)
    cv2.rectangle(frame, (1, 56), (filled, 62), (0, 220, 120), -1)

    # Sentence bar
    cv2.rectangle(frame, (0, 430), (640, 480), (20, 20, 20), -1)
    sentence_text = " ".join(sentence[-6:])
    cv2.putText(frame, f"Sentence: {sentence_text}",
                (10, 463), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 100), 2)

    # Hint
    cv2.putText(frame, "Q=quit  C=clear sentence",
                (330, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow('LSTM Word Signs Tester', frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        sentence.clear()
        last_spoken = ""

cap.release()
cv2.destroyAllWindows()
hands.close()
print("Session ended.")
print("Final sentence:", " ".join(sentence))
