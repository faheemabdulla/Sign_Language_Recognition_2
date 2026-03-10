"""
SignBridge FastAPI WebSocket Server
Handles real-time sign language recognition for ASL, Malayalam, and Word Signs.
"""
import asyncio
import base64
import concurrent.futures
import os
import pickle
import time
from typing import Optional

# Thread pool for running blocking TF inference without blocking the event loop
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from preprocess_landmarks import normalize_landmarks

# ─── App Setup ────────────────────────────────────────────────────────────────
app = FastAPI(title="SignBridge API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── MediaPipe ────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
)

# ─── Model & Label Loading ────────────────────────────────────────────────────
print("Loading ASL model...")
asl_model = tf.keras.models.load_model("sign_language_model.h5")
with open("label_encoder.pickle", "rb") as f:
    asl_encoder = pickle.load(f)

print("Loading Malayalam model...")
malayalam_model = tf.keras.models.load_model("malayalam_static_model.h5")
with open("malayalam_static_label_encoder.pickle", "rb") as f:
    malayalam_encoder = pickle.load(f)

print("Loading Word model...")
WORD_USE_LSTM = False
try:
    word_model = tf.keras.models.load_model("word_lstm_model.h5")
    WORD_USE_LSTM = True
    print("  Loaded LSTM word model (word_lstm_model.h5) ✓")
except Exception:
    word_model = tf.keras.models.load_model("word_static_model.h5")
    print("  LSTM model not found — using static word model (word_static_model.h5) ✓")

WORD_ACTIONS = ["hello", "thanks", "iloveyou", "nothing", "yes", "no"]
WORD_PRONUNCIATION = {
    "hello": "Hello", "thanks": "Thank you", "iloveyou": "I love you",
    "nothing": "", "yes": "Yes", "no": "No",
}
WORD_SEQUENCE_LEN = 30

print("All models loaded ✓")

# ─── Malayalam Character Map ──────────────────────────────────────────────────
MALAYALAM_MAP = {
    "a": "അ", "aa": "ആ", "i": "ഇ", "ee": "ഈ", "u": "ഉ", "oo": "ഊ",
    "r": "ഋ", "e": "എ", "ae": "ഏ", "ai": "ഐ", "o": "ഒ", "oa": "ഓ",
    "au": "ഔ", "am": "അം", "ah": "അഃ",
    "ka": "ക", "kha": "ഖ", "ga": "ഗ", "gha": "ഘ", "nga": "ങ",
    "cha": "ച", "chha": "ഛ", "ja": "ജ", "jha": "ഝ", "nja": "ഞ",
    "ta": "ട", "tha": "ഠ", "da": "ഡ", "dha": "ഢ", "na": "ണ",
    "tha2": "ത", "thha": "ഥ", "da2": "ദ", "dha2": "ധ", "na2": "ന",
    "pa": "പ", "pha": "ഫ", "ba": "ബ", "bha": "ഭ", "ma": "മ",
    "ya": "യ", "ra": "ര", "la": "ല", "va": "വ", "sha": "ശ",
    "sha2": "ഷ", "sa": "സ", "ha": "ഹ", "la2": "ള", "zha": "ഴ", "ra2": "റ",
    "space": " ", "del": "DEL", "nothing": "",
}

# ─── Utility: Extract Landmarks from Frame ────────────────────────────────────
def extract_landmarks(frame_bgr):
    """Returns (raw_row, landmarks_normalized, annotated_frame_bgr) or (None, None, annotated)."""
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(img_rgb)
    annotated = frame_bgr.copy()

    if not results.multi_hand_landmarks:
        return None, None, annotated

    hand_lm = results.multi_hand_landmarks[0]

    # Draw skeleton on annotated frame
    mp.solutions.drawing_utils.draw_landmarks(
        annotated, hand_lm, mp_hands.HAND_CONNECTIONS,
        mp.solutions.drawing_utils.DrawingSpec(color=(0, 255, 200), thickness=2, circle_radius=3),
        mp.solutions.drawing_utils.DrawingSpec(color=(0, 180, 140), thickness=2),
    )

    # Build raw row AND compute flipped row (mirror X around hand centre)
    cx = np.mean([lm.x for lm in hand_lm.landmark])
    row_normal = []
    row_flipped = []
    for lm in hand_lm.landmark:
        row_normal.extend([lm.x, lm.y])
        row_flipped.extend([(2 * cx) - lm.x, lm.y])

    norm_normal  = normalize_landmarks(row_normal)
    norm_flipped = normalize_landmarks(row_flipped)
    return norm_normal, norm_flipped, annotated


def dual_predict(model, encoder, norm_normal, norm_flipped):
    """Run BOTH orientations in ONE batched forward pass — 2× faster than two separate calls."""
    # Stack into a single (2, 42) batch so TF does one matrix multiply
    batch  = np.vstack([norm_normal, norm_flipped]).astype(np.float32)
    preds  = model(batch, training=False).numpy()   # direct call, no predict() overhead
    best   = preds[0] if np.max(preds[0]) >= np.max(preds[1]) else preds[1]
    label      = encoder.inverse_transform([np.argmax(best)])[0]
    confidence = float(np.max(best))
    return label, confidence


def single_predict_word(model, norm_normal):
    """Single-orientation prediction for word signs."""
    inp  = np.array(norm_normal, dtype=np.float32).reshape(1, 42)
    pred = model(inp, training=False).numpy()[0]
    return pred

def frame_to_base64(frame_bgr: np.ndarray) -> str:
    """Encode an OpenCV BGR frame to a base64 JPEG string."""
    _, buffer = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return base64.b64encode(buffer).decode("utf-8")

def decode_frame(b64_str: str) -> Optional[np.ndarray]:
    """Decode a base64 JPEG string into an OpenCV BGR frame."""
    try:
        data = base64.b64decode(b64_str)
        arr = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None

# ─── Session State ────────────────────────────────────────────────────────────
class SessionState:
    def __init__(self, confidence_threshold=0.85, stability_frames=8):
        self.sentence = ""
        self.current_sign = ""
        self.count = 0
        self.last_added = ""
        self.last_action_time = time.time()
        self.has_spoken = True
        self.empty_frames = 0
        self.confidence_threshold = confidence_threshold
        self.stability_frames = stability_frames
        self.clear_threshold = 45

    def process_prediction(self, predicted_char: str, confidence: float):
        """Update state with a new prediction. Returns dict of actions."""
        events = {"added": False, "deleted": False, "cleared": False}

        if confidence < self.confidence_threshold:
            self.empty_frames += 1
            if self.empty_frames > 15:
                self.last_added = ""
            self.count = 0
            return events

        self.empty_frames = 0
        self.last_action_time = time.time()
        self.has_spoken = False

        if predicted_char == self.current_sign:
            self.count += 1
        else:
            self.current_sign = predicted_char
            self.count = 0

        if predicted_char == "del" and self.count >= self.stability_frames:
            if self.count == self.stability_frames:
                self.sentence = self.sentence[:-1]
                self.last_action_time = time.time()
                events["deleted"] = True
            elif self.count >= self.clear_threshold:
                self.sentence = ""
                self.count = 0
                self.last_added = ""
                events["cleared"] = True

        elif (self.count >= self.stability_frames
              and predicted_char not in ("nothing", "del")
              and predicted_char != self.last_added):
            if predicted_char == "space":
                self.sentence += " "
            else:
                self.sentence += predicted_char
            self.last_added = predicted_char
            self.last_action_time = time.time()
            self.count = 0
            events["added"] = True

        return events


# ─── WebSocket: ASL ───────────────────────────────────────────────────────────
@app.websocket("/ws/asl")
async def ws_asl(websocket: WebSocket):
    await websocket.accept()
    state = SessionState(confidence_threshold=0.90)
    try:
        while True:
            msg = await websocket.receive_json()
            action = msg.get("action", "frame")

            if action == "clear":
                state.sentence = ""
                state.has_spoken = True
                await websocket.send_json({"sentence": "", "event": "cleared"})
                continue

            frame_b64 = msg.get("frame")
            if not frame_b64:
                continue

            frame = decode_frame(frame_b64)
            if frame is None:
                continue
            frame = cv2.flip(frame, 1)

            norm_n, norm_f, annotated = extract_landmarks(frame)
            predicted_char = "..."
            confidence = 0.0

            if norm_n is not None:
                # Dual prediction: pick the orientation with higher confidence
                predicted_char, confidence = dual_predict(asl_model, asl_encoder, norm_n, norm_f)

            events = state.process_prediction(predicted_char, confidence)

            response = {
                "predicted": predicted_char,
                "confidence": round(confidence * 100, 1),
                "sentence": state.sentence,
                "frame": frame_to_base64(annotated),
            }
            if events.get("cleared"):
                response["event"] = "cleared"
            elif events.get("deleted"):
                response["event"] = "deleted"

            await websocket.send_json(response)

    except WebSocketDisconnect:
        pass


# ─── WebSocket: Malayalam ─────────────────────────────────────────────────────
@app.websocket("/ws/malayalam")
async def ws_malayalam(websocket: WebSocket):
    await websocket.accept()
    state = SessionState(confidence_threshold=0.85)
    try:
        while True:
            msg = await websocket.receive_json()
            action = msg.get("action", "frame")

            if action == "clear":
                state.sentence = ""
                state.has_spoken = True
                await websocket.send_json({"sentence": "", "event": "cleared"})
                continue

            frame_b64 = msg.get("frame")
            if not frame_b64:
                continue

            frame = decode_frame(frame_b64)
            if frame is None:
                continue
            frame = cv2.flip(frame, 1)

            norm_n, norm_f, annotated = extract_landmarks(frame)
            predicted_raw = "..."
            predicted_display = "..."
            confidence = 0.0

            if norm_n is not None:
                # Dual prediction for Malayalam too
                predicted_raw, confidence = dual_predict(malayalam_model, malayalam_encoder, norm_n, norm_f)
                predicted_display = MALAYALAM_MAP.get(predicted_raw, predicted_raw)

            state.process_prediction(predicted_raw, confidence)

            # Build display sentence using Malayalam chars
            display_sentence = ""
            for char in state.sentence:
                display_sentence += MALAYALAM_MAP.get(char, char)
            display_sentence = state.sentence  # keep raw, frontend can map

            await websocket.send_json({
                "predicted": predicted_display,
                "predicted_raw": predicted_raw,
                "confidence": round(confidence * 100, 1),
                "sentence": state.sentence,
                "frame": frame_to_base64(annotated),
            })
    except WebSocketDisconnect:
        pass


# ─── WebSocket: Word Signs ────────────────────────────────────────────────────
@app.websocket("/ws/word")
async def ws_word(websocket: WebSocket):
    import collections
    await websocket.accept()

    # One rolling buffer per WebSocket connection — holds last 30 frames
    frame_buffer    = collections.deque(maxlen=WORD_SEQUENCE_LEN)
    last_spoken     = ""
    sentence        = ""
    current_sign    = ""
    stability_count = 0
    STABILITY       = 5
    THRESHOLD       = 0.70

    try:
        while True:
            msg    = await websocket.receive_json()
            action = msg.get("action", "frame")

            if action == "clear":
                sentence    = ""
                last_spoken = ""
                frame_buffer.clear()
                await websocket.send_json({"sentence": "", "event": "cleared"})
                continue

            frame_b64 = msg.get("frame")
            if not frame_b64:
                continue

            frame = decode_frame(frame_b64)
            if frame is None:
                continue
            frame = cv2.flip(frame, 1)

            norm_n, norm_f, annotated = extract_landmarks(frame)

            # Push frame into buffer (zeros if no hand detected)
            keypoints = np.array(norm_n if norm_n is not None else [0.0] * 42, dtype=np.float32)
            frame_buffer.append(keypoints)

            predicted_word = "..."
            confidence     = 0.0

            if WORD_USE_LSTM:
                # LSTM path — only predict when buffer is full (30 frames)
                if len(frame_buffer) == WORD_SEQUENCE_LEN:
                    seq  = np.array(frame_buffer, dtype=np.float32).reshape(1, WORD_SEQUENCE_LEN, 42)
                    pred = word_model(seq, training=False).numpy()[0]
                    confidence     = float(np.max(pred))
                    predicted_word = WORD_ACTIONS[int(np.argmax(pred))]
            else:
                # Static fallback — single frame prediction
                if norm_n is not None:
                    pred           = single_predict_word(word_model, norm_n)
                    confidence     = float(np.max(pred))
                    predicted_word = WORD_ACTIONS[int(np.argmax(pred))]

            # Stability logic
            speak_word = None
            if confidence > THRESHOLD and predicted_word not in ("nothing", "..."):
                if predicted_word == current_sign:
                    stability_count += 1
                else:
                    current_sign    = predicted_word
                    stability_count = 0

                if stability_count >= STABILITY and predicted_word != last_spoken:
                    sentence        = (sentence + " " + predicted_word).strip()
                    speak_word      = WORD_PRONUNCIATION.get(predicted_word, predicted_word)
                    last_spoken     = predicted_word
                    stability_count = 0
            else:
                if predicted_word == "nothing":
                    last_spoken = ""
                stability_count = 0

            await websocket.send_json({
                "predicted":  predicted_word if predicted_word != "nothing" else "...",
                "confidence": round(confidence * 100, 1),
                "sentence":   sentence,
                "speak":      speak_word,
                "frame":      frame_to_base64(annotated),
            })
    except WebSocketDisconnect:
        pass


# ─── REST: Speak ──────────────────────────────────────────────────────────────
class SpeakRequest(BaseModel):
    text: str
    lang: str = "en"

@app.post("/speak")
async def speak(req: SpeakRequest):
    """Generate TTS audio and return as base64 MP3."""
    try:
        from gtts import gTTS
        import tempfile
        text = req.text.strip()
        if not text:
            return JSONResponse({"error": "empty text"}, status_code=400)
        tts = gTTS(text=text, lang=req.lang)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tts.save(tmp.name)
            tmp_path = tmp.name
        with open(tmp_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode("utf-8")
        os.unlink(tmp_path)
        return {"audio": audio_b64}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/health")
def health():
    return {"status": "ok", "models": ["asl", "malayalam", "word"],
            "word_mode": "lstm" if WORD_USE_LSTM else "static"}
