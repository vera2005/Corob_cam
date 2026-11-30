import os
import time
import json
import pickle
import cv2
import numpy as np
from collections import deque
from ultralytics import YOLO

print("=== СЕНСОРНЫЙ МОДУЛЬ (Raspberry Pi + ONNX) ===\n")

# ==========================================
# 🔑 РЕЖИМ РАБОТЫ
# ==========================================
SHOW_GUI = True  # True = показывать окно, False = только консоль (headless)

# ==========================================
# 1. НАСТРОЙКИ (должны совпадать с ноутбуком)
# ==========================================
OWNER_HEIGHT_CM = 165.0
OWNER_SHOULDER_WIDTH_CM = 37.0
FOCAL_LENGTH_CONSTANT = 962

THRESHOLD_HIGH = 0.80
THRESHOLD_LOW = 0.70
EMA_ALPHA = 0.5
EMA_COORDS = 0.5
EMA_DIST = 0.4
MIN_OWNER_FRAMES = 5
MAX_DELTA_COORDS = 0.08
MAX_DELTA_DIST = 8.0
CONFIRM_FRAMES = 5

OUTPUT_RATE_HZ = 10

# Пути к файлам внутри малинки
ONNX_MODEL = "models/osnet_x0_25.onnx"
OWNER_FILE = "models/owner_gallery.pkl"

# ==========================================
# 2. ЗАГРУЗКА МОДЕЛЕЙ
# ==========================================
print("Загрузка YOLOv8n...")
yolo = YOLO('yolov8n.pt')

print(f"Загрузка ONNX: {ONNX_MODEL}")
if not os.path.exists(ONNX_MODEL):
    print(f"❌ Файл не найден: {ONNX_MODEL}")
    exit(1)

import onnxruntime as ort

net = ort.InferenceSession(ONNX_MODEL, providers=['CPUExecutionProvider'])
print("✓ OSNet загружена через onnxruntime")

print(f"Загрузка галереи: {OWNER_FILE}")
if not os.path.exists(OWNER_FILE):
    print(f"❌ Файл не найден: {OWNER_FILE}")
    exit(1)

with open(OWNER_FILE, 'rb') as f:
    owner_data = pickle.load(f)
    owner_gallery = owner_data['gallery'].astype(np.float32)
    owner_gallery = owner_gallery / np.linalg.norm(owner_gallery, axis=1, keepdims=True)

print(f"✓ Галерея: {owner_data['count']} векторов\n")

# ==========================================
# 3. КАМЕРА
# ==========================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Камера не открылась. Проверь подключение (обычно /dev/video0)")
    exit(1)

fps = cap.get(cv2.CAP_PROP_FPS) or 30
send_interval_frames = max(1, int(fps / OUTPUT_RATE_HZ))
print(f"Камера: {fps:.1f} FPS | Отправка данных: {OUTPUT_RATE_HZ} Гц")
print(f"Режим: {'GUI (с окном)' if SHOW_GUI else 'Headless (только консоль)'}\n")


# ==========================================
# 4. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ==========================================
def calc_distance(bbox, frame_shape):
    x, y, w, h = bbox
    ih, iw = frame_shape[:2]
    if h > ih * 0.4 and (y + h) < ih * 0.95:
        return (OWNER_HEIGHT_CM * FOCAL_LENGTH_CONSTANT) / h
    if (w / h) > 0.35 and w > 40:
        return (OWNER_SHOULDER_WIDTH_CM * FOCAL_LENGTH_CONSTANT) / w
    return 0.0


def step_limit(value, prev, max_step):
    if prev is None: return value
    delta = value - prev
    if abs(delta) > max_step:
        return prev + max_step * np.sign(delta)
    return value


def draw_center_cross(frame):
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.line(frame, (cx - 20, cy), (cx + 20, cy), (255, 255, 0), 2)
    cv2.line(frame, (cx, cy - 20), (cx, cy + 20), (255, 255, 0), 2)
    cv2.circle(frame, (cx, cy), 4, (255, 255, 0), -1)


# Словари для хранения состояния треков
track_hist, track_ema, track_status, track_owner_count = {}, {}, {}, {}
track_ema_x, track_ema_y, track_dist_buffer, track_ema_dist = {}, {}, {}, {}

# ==========================================
# 5. ГЛАВНЫЙ ЦИКЛ
# ==========================================
frame_count = 0
last_send_frame = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        results = yolo.track(frame, persist=True, conf=0.35, iou=0.3, verbose=False)

        annotated = frame.copy() if SHOW_GUI else None

        owner_detected = False
        owner_info = None

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)

            for box, tid in zip(boxes, track_ids):
                x1, y1, x2, y2 = map(int, box)
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0 or (y2 - y1) < 50:
                    continue

                # --- РАСПОЗНАВАНИЕ ЧЕРЕЗ ONNXRUNTIME ---
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (128, 256))

                blob = resized.astype(np.float32) / 255.0
                blob = (blob - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225],
                                                                                             dtype=np.float32)
                blob = np.transpose(blob, (2, 0, 1))
                blob = np.expand_dims(blob, axis=0)
                blob = blob.astype(np.float32)

                outputs = net.run(['output'], {'input': blob})
                feat = outputs[0].flatten().astype(np.float32)

                n = np.linalg.norm(feat)
                if n > 0:
                    feat = feat / n

                sims = owner_gallery @ feat
                sim = float(np.max(sims))

                # --- ЛОГИКА ТРЕКИНГА ---
                if tid not in track_hist:
                    track_hist[tid] = deque(maxlen=CONFIRM_FRAMES)
                    track_ema[tid] = sim
                    track_status[tid] = 'stranger'
                    track_owner_count[tid] = 0

                track_hist[tid].append(sim)
                track_ema[tid] = EMA_ALPHA * sim + (1 - EMA_ALPHA) * track_ema[tid]
                ema_sim = track_ema[tid]

                if track_status[tid] == 'stranger':
                    if ema_sim > THRESHOLD_HIGH:
                        track_status[tid] = 'owner'
                        track_owner_count[tid] = CONFIRM_FRAMES
                else:
                    if ema_sim > THRESHOLD_LOW:
                        track_owner_count[tid] = MIN_OWNER_FRAMES
                    else:
                        track_owner_count[tid] -= 1
                        if track_owner_count[tid] <= 0:
                            track_status[tid] = 'stranger'

                is_owner = track_status[tid] == 'owner'

                # --- РАССТОЯНИЕ И КООРДИНАТЫ ---
                bbox = (x1, y1, x2 - x1, y2 - y1)
                raw_dist = calc_distance(bbox, frame.shape)

                if raw_dist > 0:
                    if tid not in track_dist_buffer:
                        track_dist_buffer[tid] = deque(maxlen=3)
                    track_dist_buffer[tid].append(raw_dist)
                    median_dist = float(np.median(track_dist_buffer[tid]))

                    if tid in track_ema_dist:
                        delta_dist = median_dist - track_ema_dist[tid]
                        if abs(delta_dist) > MAX_DELTA_DIST:
                            median_dist = track_ema_dist[tid] + MAX_DELTA_DIST * np.sign(delta_dist)

                    if tid not in track_ema_dist:
                        track_ema_dist[tid] = median_dist
                    else:
                        track_ema_dist[tid] = EMA_DIST * median_dist + (1 - EMA_DIST) * track_ema_dist[tid]
                    avg_dist = track_ema_dist[tid]
                else:
                    avg_dist = track_ema_dist.get(tid, 0.0)

                # Координаты
                center_x_px = (x1 + x2) / 2
                center_y_px = (y1 + y2) / 2
                h_frame, w_frame = frame.shape[:2]
                raw_x_norm = (center_x_px / w_frame) * 2 - 1
                raw_y_norm = -((center_y_px / h_frame) * 2 - 1)

                if tid in track_ema_x:
                    delta_x = raw_x_norm - track_ema_x[tid]
                    if abs(delta_x) > MAX_DELTA_COORDS:
                        raw_x_norm = track_ema_x[tid] + MAX_DELTA_COORDS * np.sign(delta_x)
                if tid in track_ema_y:
                    delta_y = raw_y_norm - track_ema_y[tid]
                    if abs(delta_y) > MAX_DELTA_COORDS:
                        raw_y_norm = track_ema_y[tid] + MAX_DELTA_COORDS * np.sign(delta_y)

                if tid not in track_ema_x:
                    track_ema_x[tid] = raw_x_norm
                    track_ema_y[tid] = raw_y_norm
                else:
                    track_ema_x[tid] = EMA_COORDS * raw_x_norm + (1 - EMA_COORDS) * track_ema_x[tid]
                    track_ema_y[tid] = EMA_COORDS * raw_y_norm + (1 - EMA_COORDS) * track_ema_y[tid]

                if is_owner:
                    owner_detected = True
                    owner_info = {
                        'tid': int(tid),
                        'distance_cm': float(avg_dist),
                        'x': float(track_ema_x[tid]),
                        'y': float(track_ema_y[tid]),
                        'sim': float(ema_sim)
                    }

                # --- ОТРИСОВКА (только если SHOW_GUI=True) ---
                if SHOW_GUI:
                    color = (0, 255, 0) if is_owner else (0, 0, 255)
                    status_text = "OWNER" if is_owner else "OTHER"

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(annotated, f"ID {tid} | {status_text} | sim={sim:.2f}",
                                (x1, max(20, y1 - 35)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                    dist_text = f"{avg_dist:.0f} cm" if avg_dist > 0 else "N/A"
                    coords_text = f"({track_ema_x[tid]:+.2f}, {track_ema_y[tid]:+.2f})"
                    cv2.putText(annotated, f"{dist_text} {coords_text}",
                                (x1, max(40, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # --- ОТПРАВКА ДАННЫХ (JSON в консоль) ---
        if frame_count - last_send_frame >= send_interval_frames:
            if owner_detected and owner_info:
                packet = {
                    "s": "owner",
                    "id": owner_info['tid'],
                    "d": int(round(owner_info['distance_cm'])),
                    "x": round(owner_info['x'], 2),
                    "y": round(owner_info['y'], 2),
                    "sim": round(owner_info['sim'], 2)
                }
            else:
                packet = {"s": "none"}

            print(json.dumps(packet, separators=(',', ':')))
            last_send_frame = frame_count

        # --- GUI (только если SHOW_GUI=True) ---
        if SHOW_GUI:
            draw_center_cross(annotated)

            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 40), (0, 0, 0), -1)
            cv2.putText(annotated, f"Person: vera | HIGH={THRESHOLD_HIGH:.2f} LOW={THRESHOLD_LOW:.2f}",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.putText(annotated, "q=quit | r=reset",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            cv2.imshow('Owner Sensor (Raspberry Pi)', annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                track_hist.clear()
                track_ema.clear()
                track_status.clear()
                track_owner_count.clear()
                track_ema_x.clear()
                track_ema_y.clear()
                track_dist_buffer.clear()
                track_ema_dist.clear()
                print("История сброшена")

except KeyboardInterrupt:
    print("\n⚠️ Остановка по Ctrl+C")

cap.release()
if SHOW_GUI:
    cv2.destroyAllWindows()
print("\n✓ Камера освобождена")