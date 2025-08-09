"""
Automated Monitoring System - Full Python Script

Features:
- Motion detection via background subtraction (MOG2)
- Small-contour filtering and event aggregation
- Optional face detection using OpenCV Haar cascades
- Save snapshots and event log (CSV)
- Record short video clips on event (configurable)
- Optional email alert with snapshot (SMTP)
- Live display with FPS and status overlay

Usage:
python automated_monitoring.py

Notes:
- For email alerts, enable "Less secure apps" or use an app password (recommended).
- For IP camera, set CAMERA_SOURCE to rtsp://... or http://.../video
- Tweak thresholds and timing in CONFIG section to fit your environment.
"""

# ---------------------- Imports ----------------------
import cv2
import numpy as np
import time
import os
import csv
from datetime import datetime
import threading
import smtplib
from email.message import EmailMessage
from collections import deque

# ---------------------- CONFIG ----------------------
CAMERA_SOURCE = 0               # 0 (default webcam) or "rtsp://..." or video file path
FRAME_WIDTH = 640               # resize width (for speed). Set None to keep original
MIN_CONTOUR_AREA = 900          # minimum area (pixels) to consider as motion
MOTION_DEBOUNCE_SECONDS = 2.0   # ignore new event for this many seconds after event start
CLIP_RECORD_SECONDS = 8         # how long to record when event triggered
RECORD_FPS = 15                 # fps for saved video clips
SNAPSHOT_DIR = "snapshots"      # folder to save snapshots
CLIP_DIR = "clips"              # folder to save video clips
LOG_CSV = "events_log.csv"      # CSV logfile
SHOW_FACE_DETECTION = True      # run Haar-cascade face detector on events
FACE_SCALE_FACTOR = 1.1
FACE_MIN_NEIGHBORS = 5

# Email alert configuration (optional)
ENABLE_EMAIL_ALERT = False
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
EMAIL_USERNAME = "youremail@gmail.com"
EMAIL_APP_PASSWORD = "your_app_password"  # Use app password or secure method
EMAIL_TO = ["alert-recipient@example.com"]
EMAIL_SUBJECT = "Automated Monitoring Alert"

# Safety: make these dirs
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
os.makedirs(CLIP_DIR, exist_ok=True)

# ---------------------- Utilities ----------------------
def timestamp_str():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def safe_imwrite(path, image):
    """Write image and return True/False (wraps cv2.imwrite)."""
    try:
        cv2.imwrite(path, image)
        return True
    except Exception as e:
        print("Failed to save image:", e)
        return False

def append_log(row, csv_path=LOG_CSV):
    header = ["timestamp", "event_type", "notes", "snapshot", "clip"]
    exists = os.path.exists(csv_path)
    try:
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow(header)
            writer.writerow(row)
    except Exception as e:
        print("Could not write log:", e)

# ---------------------- Email Alert ----------------------
def send_email_alert(subject, body, image_path=None):
    if not ENABLE_EMAIL_ALERT:
        return False
    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = EMAIL_USERNAME
        msg["To"] = ", ".join(EMAIL_TO)
        msg.set_content(body)

        if image_path and os.path.exists(image_path):
            with open(image_path, "rb") as imgf:
                img_data = imgf.read()
                maintype, subtype = "image", "jpeg"
                msg.add_attachment(img_data, maintype=maintype, subtype=subtype, filename=os.path.basename(image_path))

        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as s:
            s.ehlo()
            s.starttls()
            s.login(EMAIL_USERNAME, EMAIL_APP_PASSWORD)
            s.send_message(msg)
        print("Email alert sent.")
        return True
    except Exception as e:
        print("Failed to send email:", e)
        return False

# ---------------------- Clip Recorder Thread ----------------------
def record_clip(frames_queue, frame_size, clip_path, fps=RECORD_FPS, duration=CLIP_RECORD_SECONDS):
    """
    Pop frames from frames_queue and write to video file for duration seconds.
    frames_queue: deque of recent frames (BGR)
    """
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(clip_path, fourcc, fps, frame_size)
    start = time.time()
    try:
        # first write buffered frames (if any)
        while frames_queue:
            f = frames_queue.popleft()
            out.write(f)
        # then keep writing live frames until duration passes
        while time.time() - start < duration:
            # sleep small amount - frames should be pushed by main loop into queue if available
            time.sleep(0.05)
            # main thread will push frames to a shared queue name frames_queue_live (not used here)
            # This design expects that main loop pushes frames into frames_queue (thread-safe deque).
            while frames_queue:
                f = frames_queue.popleft()
                out.write(f)
    except Exception as e:
        print("Error while recording clip:", e)
    finally:
        out.release()
        print("Clip saved:", clip_path)

# ---------------------- Face Detector ----------------------
face_cascade = None
if SHOW_FACE_DETECTION:
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if face_cascade.empty():
            print("Warning: Haar cascade load failed.")
            face_cascade = None
    except Exception as e:
        print("Face cascade init error:", e)
        face_cascade = None

# ---------------------- Main Monitoring Loop ----------------------
def main():
    print("Starting Automated Monitoring System...")
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    if not cap.isOpened():
        print("ERROR: Could not open camera source:", CAMERA_SOURCE)
        return

    # frame size for writers
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Camera read failed.")
        return

    # resize first frame if requested
    if FRAME_WIDTH is not None and frame.shape[1] != FRAME_WIDTH:
        scale = FRAME_WIDTH / frame.shape[1]
        frame = cv2.resize(frame, (FRAME_WIDTH, int(frame.shape[0] * scale)))
    frame_h, frame_w = frame.shape[:2]
    frame_size = (frame_w, frame_h)

    # background subtractor (MOG2)
    back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)

    # small circular buffer of recent frames to include a bit before motion start
    pre_event_buffer = deque(maxlen=int(RECORD_FPS * 2))  # ~2 seconds of frames
    # queue for clip writer thread (shared)
    clip_frame_queue = deque()

    last_event_time = 0
    event_active = False
    fps_prev = time.time()
    fps = 0

    print("Monitoring... Press ESC to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Stream ended or read error.")
            break

        if FRAME_WIDTH is not None and frame.shape[1] != FRAME_WIDTH:
            scale = FRAME_WIDTH / frame.shape[1]
            frame = cv2.resize(frame, (FRAME_WIDTH, int(frame.shape[0] * scale)))

        display_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Keep pre-event frames
        pre_event_buffer.append(frame.copy())

        # Apply background subtraction
        fg_mask = back_sub.apply(gray)

        # Morphology to reduce noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, kernel, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        motion_boxes = []
        for cnt in contours:
            if cv2.contourArea(cnt) < MIN_CONTOUR_AREA:
                continue
            x,y,w,h = cv2.boundingRect(cnt)
            motion_boxes.append((x,y,w,h))
            cv2.rectangle(display_frame, (x,y), (x+w, y+h), (0,255,0), 2)

        # If motion detected
        if motion_boxes:
            now = time.time()
            if (not event_active) and (now - last_event_time > MOTION_DEBOUNCE_SECONDS):
                # Event started
                event_active = True
                last_event_time = now
                event_ts = timestamp_str()
                snapshot_path = os.path.join(SNAPSHOT_DIR, f"{event_ts}.jpg")
                safe_imwrite(snapshot_path, frame)
                notes = f"motion_boxes={len(motion_boxes)}"
                # run face detection on snapshot if enabled
                faces_detected = 0
                if face_cascade is not None:
                    gray_snap = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray_snap, scaleFactor=FACE_SCALE_FACTOR, minNeighbors=FACE_MIN_NEIGHBORS)
                    faces_detected = len(faces)
                    for (fx,fy,fw,fh) in faces:
                        cv2.rectangle(display_frame, (fx,fy), (fx+fw, fy+fh), (255,0,0), 2)
                    notes += f",faces={faces_detected}"

                print(f"[{datetime.now()}] Motion event started. {notes}")
                append_log([datetime.now().isoformat(), "motion_start", notes, snapshot_path, ""], LOG_CSV)

                # Prepare clip writer thread: seed with pre-event buffer
                clip_name = f"{event_ts}.mp4"
                clip_path = os.path.join(CLIP_DIR, clip_name)
                # push pre-buffer frames into clip_frame_queue
                while pre_event_buffer:
                    clip_frame_queue.append(pre_event_buffer.popleft())
                # Start a thread to record for CLIP_RECORD_SECONDS
                t = threading.Thread(target=record_clip, args=(clip_frame_queue, frame_size, clip_path, RECORD_FPS, CLIP_RECORD_SECONDS), daemon=True)
                t.start()

                # Send email alert with snapshot (asynchronous)
                if ENABLE_EMAIL_ALERT:
                    email_body = f"Motion detected at {datetime.now().isoformat()} with {len(motion_boxes)} moving regions; faces={faces_detected}"
                    threading.Thread(target=send_email_alert, args=(EMAIL_SUBJECT, email_body, snapshot_path), daemon=True).start()

            # While motion continues, push frames to clip queue for recording
            # but keep queue length bounded to avoid memory explosion
            if len(clip_frame_queue) < RECORD_FPS * (CLIP_RECORD_SECONDS + 2):
                clip_frame_queue.append(frame.copy())

            last_event_time = time.time()  # update last activity time

        else:
            # No motion — if event was active and enough time passed, close event
            if event_active and (time.time() - last_event_time > MOTION_DEBOUNCE_SECONDS):
                # event ended
                event_active = False
                end_ts = timestamp_str()
                print(f"[{datetime.now()}] Motion event ended.")
                append_log([datetime.now().isoformat(), "motion_end", "", "", ""], LOG_CSV)
                # clip_thread is writing in background and will close after duration

        # Overlay status and FPS
        now_t = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / (now_t - fps_prev + 1e-6)) if fps != 0 else 1.0 / (now_t - fps_prev + 1e-6)
        fps_prev = now_t
        status_text = f"Status: {'ALERT' if event_active else 'Idle'} | Motion regions: {len(motion_boxes)}"
        cv2.putText(display_frame, status_text, (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 1)
        cv2.putText(display_frame, f"FPS: {int(fps)}", (10, frame_size[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 1)

        cv2.imshow("Automated Monitoring - Live", display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            print("Exit requested by user.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Monitoring stopped.")

# ---------------------- Entry ----------------------
if __name__ == "__main__":
    main()
