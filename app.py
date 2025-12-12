# app_improved.py
import os
import time
import json
import tempfile
import threading
import queue
from collections import deque, Counter

import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector
from keras.models import load_model
from flask import Flask, render_template, Response, jsonify, request, send_file, stream_with_context

# TTS (optional, handles missing libraries)
try:
    import pyttsx3
    from googletrans import Translator
    from gtts import gTTS
    TRANS_SL_AVAILABLE = True
except ImportError:
    pyttsx3 = None
    Translator = None
    gTTS = None
    TRANS_SL_AVAILABLE = False

# ------------- CONFIG -------------
class Config:
    MODEL_PATH = "cnn_skeleton_AZ.h5"
    CLASS_JSON = "class_names.json"
    IMG_SIZE = 128
    PRED_BUFFER_SIZE = 15
    COMMIT_THRESHOLD = 10
    NO_HAND_LIMIT = 15  # Increased slightly for better word separation
    CAM_DEVICE = 0
    GESTURE_COOLDOWN = 0.5  # seconds

# ------------- APP & SHARED STATE SETUP -------------
app = Flask(__name__, template_folder="templates", static_folder="static")

class PredictionState:
    """Encapsulates all shared state for thread-safe access."""
    def __init__(self):
        self.lock = threading.Lock()
        self.predicted_char = None
        self.raw_sentence = ""
        self.corrected_sentence = ""
        self.pred_buffer = deque(maxlen=Config.PRED_BUFFER_SIZE)
        self.emitted_sequence = []
        self.last_gesture_time = 0
        self.no_hand_frames = 0
        self.latest_frame_jpeg = None

    def add_prediction(self, label, conf):
        with self.lock:
            self.pred_buffer.append(label)
            items = [p for p in self.pred_buffer if p is not None]
            if not items:
                return

            counter = Counter(items)
            mode, count = counter.most_common(1)[0]

            if count >= Config.COMMIT_THRESHOLD:
                self.predicted_char = mode
                self.raw_sentence += mode
                self.emitted_sequence.append({"time": time.time(), "char": mode, "conf": float(conf)})
                self.pred_buffer.clear()

    def handle_no_hand(self):
        with self.lock:
            self.no_hand_frames += 1
            self.pred_buffer.append(None)
            if self.no_hand_frames >= Config.NO_HAND_LIMIT:
                if self.raw_sentence and not self.raw_sentence.endswith(" "):
                    self.raw_sentence += " "
                    self.emitted_sequence.append({"time": time.time(), "char": " ", "conf": 1.0})
                self.no_hand_frames = 0
                self.pred_buffer.clear()
    
    def handle_gesture(self, gesture):
        current_time = time.time()
        with self.lock:
            if (current_time - self.last_gesture_time) < Config.GESTURE_COOLDOWN:
                return # Cooldown active

            if gesture == "THUMBS_UP":
                if not self.raw_sentence.endswith(" "):
                    self.raw_sentence += " "
                self.emitted_sequence.append({"time": time.time(), "char": " ", "conf": 1.0})
                self.last_gesture_time = current_time

            elif gesture == "V_SIGN":
                if self.raw_sentence:
                    self.raw_sentence = self.raw_sentence[:-1]
                self.emitted_sequence.append({"time": time.time(), "char": "<DEL>", "conf": 1.0})
                self.last_gesture_time = current_time

    def clear(self):
        with self.lock:
            self.predicted_char = None
            self.raw_sentence = ""
            self.corrected_sentence = ""
            self.pred_buffer.clear()
            self.emitted_sequence.clear()
    
    def get_sse_payload(self):
        with self.lock:
            return {
                "predicted_char": self.predicted_char,
                "raw_sentence": self.raw_sentence,
                "corrected_sentence": self.corrected_sentence,
            }

state = PredictionState()
prediction_queue = queue.Queue(maxsize=5) # Queue for decoupling prediction

# ------------- MODEL & CV SETUP -------------
model = load_model(Config.MODEL_PATH)
with open(Config.CLASS_JSON, "r") as f:
    idx2label = {int(k): v for k, v in json.load(f).items()}

detector = HandDetector(detectionCon=0.8, maxHands=1)
cap = cv2.VideoCapture(Config.CAM_DEVICE)
if not cap.isOpened():
    raise IOError(f"Cannot open camera {Config.CAM_DEVICE}")

# ------------- HELPER FUNCTIONS -------------
def crop_with_margin(frame, x, y, w, h, margin=0.2):
    h_img, w_img = frame.shape[:2]
    x1m = max(0, int(x - margin * w))
    x2m = min(w_img, int(x + w + margin * w))
    y1m = max(0, int(y - margin * h))
    y2m = min(h_img, int(y + h + margin * h))
    return frame[y1m:y2m, x1m:x2m]

def predict_from_crop(crop):
    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(gray, (Config.IMG_SIZE, Config.IMG_SIZE))
        x = (img.astype("float32") / 255.0).reshape(1, Config.IMG_SIZE, Config.IMG_SIZE, 1)
        preds = model.predict(x, verbose=0)[0]
        idx = np.argmax(preds)
        return idx2label.get(idx), float(preds[idx])
    except Exception:
        return None, 0.0

# ------------- BACKGROUND THREADS -------------
stop_event = threading.Event()

def capture_thread_func():
    """Producer: Captures frames, finds hands, and puts crops into a queue."""
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.02)
            continue

        frame = cv2.flip(frame, 1)
        hands, annotated_frame = detector.findHands(frame, draw=True, flipType=False)

        if hands:
            state.no_hand_frames = 0
            hand = hands[0]
            x, y, w, h = hand['bbox']
            
            # Gesture detection
            fingers = detector.fingersUp(hand)
            gesture = None
            if fingers == [1, 0, 0, 0, 0]: gesture = "THUMBS_UP"
            elif fingers == [0, 1, 1, 0, 0]: gesture = "V_SIGN"

            if gesture:
                state.handle_gesture(gesture)
            else:
                crop = crop_with_margin(annotated_frame, x, y, w, h)
                if crop.size > 0 and not prediction_queue.full():
                    prediction_queue.put(crop) # Put item in queue for predictor
        else:
            state.handle_no_hand()

        # Overlay text
        payload = state.get_sse_payload()
        cv2.putText(annotated_frame, f"Detected: {payload['predicted_char'] or '-'}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
        cv2.putText(annotated_frame, f"Sentence: {payload['raw_sentence']}", (10, annotated_frame.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        # Encode frame for streaming
        ret, buf = cv2.imencode('.jpg', annotated_frame)
        if ret:
            with state.lock:
                state.latest_frame_jpeg = buf.tobytes()

    cap.release()

def prediction_thread_func():
    """Consumer: Takes crops from queue, predicts, and updates state."""
    while not stop_event.is_set():
        try:
            crop = prediction_queue.get(timeout=1)
            label, conf = predict_from_crop(crop)
            if label:
                state.add_prediction(label, conf)
            prediction_queue.task_done()
        except queue.Empty:
            continue

# ------------- FLASK STREAMS & ENDPOINTS -------------
def gen_frames():
    while not stop_event.is_set():
        with state.lock:
            frame = state.latest_frame_jpeg
        if frame is None:
            time.sleep(0.05)
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

def sse_stream():
    while not stop_event.is_set():
        payload = state.get_sse_payload()
        yield f"data: {json.dumps(payload)}\n\n"
        time.sleep(0.1)

@app.route('/')
def root(): 
    return render_template('index.html')

@app.route('/video_feed')
def video_feed(): 
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stream')
def stream(): 
    return Response(stream_with_context(sse_stream()), mimetype='text/event-stream')

@app.route('/status')
def status(): 
    return jsonify(state.get_sse_payload())

@app.route('/clear', methods=['POST'])
def clear():
    state.clear()
    return jsonify({"ok": True})

@app.route('/correct', methods=['POST'])
def correct_sentence():
    """Simple sentence correction - you can enhance this with better NLP"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({"ok": False, "error": "No text provided"})
        
        # Simple capitalization and spacing correction
        corrected = text.capitalize()
        
        # Add period if missing
        if corrected and not corrected.endswith(('.', '!', '?')):
            corrected += '.'
            
        # Update the state
        with state.lock:
            state.corrected_sentence = corrected
            
        return jsonify({"ok": True, "corrected": corrected})
    
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

@app.route('/speak_en', methods=['POST'])
def speak_english():
    """Speak English text using TTS"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({"ok": False, "error": "No text provided"}), 400
        
        if not TRANS_SL_AVAILABLE:
            return jsonify({"ok": False, "error": "TTS not available"}), 500
        
        # Use gTTS for English
        tts = gTTS(text=text, lang='en', slow=False)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp:
            tts.save(tmp.name)
            
            # Return the audio file
            return send_file(tmp.name, as_attachment=True, download_name='speech_en.mp3', mimetype='audio/mp3')
            
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route('/speak_hi', methods=['POST'])
def speak_hindi():
    """Translate to Hindi and speak"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({"ok": False, "error": "No text provided"}), 400
        
        if not TRANS_SL_AVAILABLE:
            return jsonify({"ok": False, "error": "Translation/TTS not available"}), 500
        
        # Translate to Hindi
        translator = Translator()
        translated = translator.translate(text, src='en', dest='hi')
        hindi_text = translated.text
        
        # Speak Hindi using gTTS
        tts = gTTS(text=hindi_text, lang='hi', slow=False)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp:
            tts.save(tmp.name)
            
            # Return the audio file
            return send_file(tmp.name, as_attachment=True, download_name='speech_hi.mp3', mimetype='audio/mp3')
            
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route('/save_session', methods=['POST'])
def save_session():
    """Save session data"""
    try:
        data = request.get_json()
        ground_truth = data.get('ground_truth', '').strip()
        
        if not ground_truth:
            return jsonify({"ok": False, "error": "No ground truth provided"})
        
        # Create sessions directory if it doesn't exist
        os.makedirs('sessions', exist_ok=True)
        
        # Prepare session data
        session_data = {
            'timestamp': time.time(),
            'ground_truth': ground_truth,
            'raw_sentence': state.raw_sentence,
            'corrected_sentence': state.corrected_sentence,
            'emitted_sequence': list(state.emitted_sequence)
        }
        
        # Save to file
        filename = f"sessions/session_{int(time.time())}.json"
        with open(filename, 'w') as f:
            json.dump(session_data, f, indent=2)
        
        # Count saved sessions
        saved_sessions = len([f for f in os.listdir('sessions') if f.endswith('.json')])
        
        return jsonify({"ok": True, "saved_len": saved_sessions})
    
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

@app.route('/export_sessions')
def export_sessions():
    """Export all sessions as a zip file"""
    try:
        import zipfile
        
        if not os.path.exists('sessions'):
            return jsonify({"ok": False, "error": "No sessions found"})
        
        # Create zip file
        zip_filename = f"sessions_export_{int(time.time())}.zip"
        with zipfile.ZipFile(zip_filename, 'w') as zipf:
            for file in os.listdir('sessions'):
                if file.endswith('.json'):
                    zipf.write(os.path.join('sessions', file), file)
        
        return send_file(zip_filename, as_attachment=True, download_name=zip_filename)
    
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

# ------------- RUN APP -------------
if __name__ == "__main__":
    capture_thread = threading.Thread(target=capture_thread_func, daemon=True)
    prediction_thread = threading.Thread(target=prediction_thread_func, daemon=True)
    
    capture_thread.start()
    prediction_thread.start()
    
    # Use a production-ready server like waitress or gunicorn
    # For development: app.run(host="0.0.0.0", port=5000)
    from waitress import serve
    print("\n--- App running. Open http://127.0.0.1:5000 ---")

    serve(app, host="0.0.0.0", port=5000)

    # Cleanup on exit
    stop_event.set()
    capture_thread.join()
    prediction_thread.join()