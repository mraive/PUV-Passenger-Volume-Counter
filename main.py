print("Script started", flush=True)

# FIX: patch torch.load to trust ultralytics weights
import torch as _torch
_original_load = _torch.load
def _patched_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
_torch.load = _patched_load

print("Importing libraries...", flush=True)
import cv2
import pygame
import threading
import pyaudio
import json
import numpy as np
import time
from ultralytics import YOLO
from supervision import ByteTrack, Detections
from scipy.signal import butter, sosfilt
from vosk import Model, KaldiRecognizer

print("Libraries loaded.", flush=True)

# SETTINGS
CAPACITY     = 10
MODEL_PATH   = "/home/rpi4/puv_system/yolov8n.pt"
VOSK_MODEL   = "/home/rpi4/puv_system/model"
SCREEN_W     = 800
SCREEN_H     = 480
AUDIO_DEVICE = None

# OCCUPANCY STATUS
def get_status(count):
    pct = count / CAPACITY
    if pct <= 0.33:
        return "KONTI", (100, 180, 100)
    elif pct <= 0.66:
        return "SAKTO", (255, 200, 50)
    else:
        return "PUNO", (220, 60, 60)

# SHARED STATE
passenger_count  = 0
para_po_detected = False

# IIR BANDPASS FILTER
def design_bandpass(low=100.0, high=4000.0, fs=16000, order=2):
    nyq = fs / 2.0
    sos = butter(order, [low / nyq, high / nyq], btype='band', output='sos')
    return sos

def apply_iir_filter(sos, audio_bytes):
    audio    = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
    filtered = sosfilt(sos, audio)
    filtered = np.clip(filtered, -32768, 32767).astype(np.int16)
    return filtered.tobytes()

# AUDIO THREAD DEFINITION
def audio_thread():
    global para_po_detected
    print("Audio thread: loading Vosk model...", flush=True)
    sos    = design_bandpass()
    vmodel = Model(VOSK_MODEL)
    rec    = KaldiRecognizer(vmodel, 16000)
    p      = pyaudio.PyAudio()
    stream = p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=16000,
        input=True,
        input_device_index=AUDIO_DEVICE,
        frames_per_buffer=8000
    )
    stream.start_stream()
    print("Audio thread running - listening for Para Po...", flush=True)
    while True:
        raw      = stream.read(4000, exception_on_overflow=False)
        filtered = apply_iir_filter(sos, raw)
        if rec.AcceptWaveform(filtered):
            result = json.loads(rec.Result())
            text   = result.get("text", "").lower()
            print(f"Heard: {text}", flush=True)
            if "para po" in text or "para" in text:
                para_po_detected = True
        else:
            partial = json.loads(rec.PartialResult())
            text    = partial.get("partial", "").lower()
            if "para po" in text or "para" in text:
                print(f"Partial match: {text}", flush=True)
                para_po_detected = True

# INITIALIZE CAMERA FIRST
print("Starting camera...", flush=True)
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    print("ERROR: Camera not found. Try changing VideoCapture index.")
    exit()
print("Camera started.", flush=True)

# Flush early blank frames while camera wakes up
time.sleep(1.5)
for _ in range(5):
    cap.read()

# START AUDIO THREAD AFTER CAMERA IS CLAIMED
print("Starting audio thread...", flush=True)
t = threading.Thread(target=audio_thread, daemon=True)
t.start()

# PYGAME SETUP
print("Starting pygame...", flush=True)
pygame.init()
screen     = pygame.display.set_mode((SCREEN_W, SCREEN_H))
pygame.display.set_caption("PUV Passenger Counter")
font_big   = pygame.font.SysFont("Arial", 64, bold=True)
font_med   = pygame.font.SysFont("Arial", 36, bold=True)
font_small = pygame.font.SysFont("Arial", 24)
clock      = pygame.time.Clock()

# YOLO + BYTETRACK
print("Loading YOLO model...", flush=True)
model   = YOLO(MODEL_PATH)
tracker = ByteTrack()
print("YOLO loaded.", flush=True)

# TRACKING STATE
para_po_timer = 0

print("System running. Press Q to quit.", flush=True)

# MAIN LOOP
while True:
    # 1. Handle Pygame Events
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            cap.release()
            pygame.quit()
            exit()
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_q:
                cap.release()
                pygame.quit()
                exit()

    # 2. Prevent OpenCV Buffer Lag
    for _ in range(2):
        cap.grab()
    ret, frame = cap.retrieve()

    if not ret or frame is None:
        continue

    # 3. Run Object Detection
    results = model(frame, classes=[0], verbose=False)[0]
    dets    = Detections.from_ultralytics(results)

    # Count everyone visible in the frame
    passenger_count = len(dets)

    # 4. Render Camera Feed
    rgb_frame      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb_frame      = np.rot90(rgb_frame)
    rgb_frame      = np.flipud(rgb_frame)
    camera_surface = pygame.surfarray.make_surface(rgb_frame)
    camera_surface = pygame.transform.scale(camera_surface, (SCREEN_W, SCREEN_H))
    screen.blit(camera_surface, (0, 0))

    # 5. Draw Bounding Boxes
    for xyxy in dets.xyxy:
        x1 = int(xyxy[0] * (SCREEN_W / 640))
        y1 = int(xyxy[1] * (SCREEN_H / 480))
        x2 = int(xyxy[2] * (SCREEN_W / 640))
        y2 = int(xyxy[3] * (SCREEN_H / 480))
        pygame.draw.rect(screen, (0, 255, 0), (x1, y1, x2 - x1, y2 - y1), 2)

    # 6. Draw HUD Status Bar
    status_text, status_color = get_status(passenger_count)
    hud_surface = font_med.render(
        f"STATUS: {status_text} | PASSENGERS: {passenger_count}/{CAPACITY}",
        True, status_color)
    bg_rect = pygame.Rect(10, 10, 500, 50)
    pygame.draw.rect(screen, (0, 0, 0), bg_rect)
    screen.blit(hud_surface, (20, 15))

    # 7. Para Po Alert
    if para_po_detected:
        if para_po_timer == 0:
            para_po_timer = time.time()
        if time.time() - para_po_timer > 3.0:
            para_po_detected = False
            para_po_timer    = 0
        else:
            alert_rect = pygame.Rect(SCREEN_W // 2 - 250, SCREEN_H // 2 - 40, 500, 80)
            pygame.draw.rect(screen, (0, 0, 0), alert_rect)
            pygame.draw.rect(screen, (255, 50, 50), alert_rect, 3)
            para_surface = font_big.render("PARA PO DETECTED!", True, (255, 50, 50))
            screen.blit(para_surface, (SCREEN_W // 2 - 230, SCREEN_H // 2 - 35))

    pygame.display.flip()
    clock.tick(30)
