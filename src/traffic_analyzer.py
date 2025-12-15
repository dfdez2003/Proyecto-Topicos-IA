"""
Módulo de análisis de tráfico vehicular.
Procesa videos para detectar, rastrear y contar vehículos en ROIs definidas.
"""

from pathlib import Path
from collections import defaultdict
import subprocess
import cv2
import numpy as np
import json

from deep_sort_realtime.deepsort_tracker import DeepSort

from config import (
    MODEL_PATH, CLASS_NAMES, COLORS, TRACKER_CONFIG,
    BOX_THICKNESS, TEXT_SCALE, TEXT_THICKNESS, MIN_CONFIDENCE
)
from rfdetr_model import RFDETR_ONNX


def process_video_for_web(video_path: Path, rois: list[dict]) -> dict:
    """
    Procesa un video para analizar tráfico vehicular en ROIs definidas.
    
    Args:
        video_path: Ruta al archivo de video
        rois: Lista de ROIs con formato [{id, x1, y1, x2, y2}, ...]
        
    Returns:
        Diccionario con rutas de archivos generados y estadísticas
    """
    # ========================================================================
    # INICIALIZACIÓN
    # ========================================================================
    
    # Definir rutas de archivos de salida
    temp_avi_path = video_path.with_name(f"temp_processed_{video_path.stem}.avi")
    output_video_path = video_path.with_name(f"processed_{video_path.name}")
    stats_path = video_path.with_name(f"stats_{video_path.stem}.json")
    progress_path = video_path.with_name(f"progress_{video_path.stem}.json")
    
    # Cargar modelo de detección y tracker
    model = RFDETR_ONNX(MODEL_PATH, class_names=CLASS_NAMES)
    tracker = DeepSort(**TRACKER_CONFIG)

    # Abrir video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ Error: No se pudo abrir el video en {video_path}")
        return {"error": "Failed to open video source."}
    
    # Obtener propiedades del video
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_original = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    processed_frames = 0

    # Inicializar VideoWriter (formato AVI temporal)
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(str(temp_avi_path), fourcc, fps_original, (width, height))
    
    if not writer.isOpened():
        print(f"❌ Error: No se pudo inicializar el VideoWriter")
        cap.release()
        return {"error": "Failed to initialize video writer"}

    # Inicializar contadores
    counted_ids = defaultdict(set)  # IDs únicos por ROI
    counts = defaultdict(lambda: defaultdict(int))  # Conteos por ROI y clase
    
    # Colores distintivos para ROIs
    roi_colors = [(102, 126, 234), (251, 147, 251), (79, 172, 254), (67, 233, 123)]
    
    print(f"🚦 Iniciando análisis de tráfico para {video_path.name}...")
    
    # Inicializar archivo de progreso
    with open(progress_path, 'w') as f:
        json.dump({
            "progress": 0,
            "status": "processing",
            "total_frames": total_frames
        }, f)
    # ========================================================================
    # BUCLE DE PROCESAMIENTO
    # ========================================================================
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        processed_frames += 1

        # --- Inferencia del modelo ---
        scores, labels, boxes, _ = model.predict_from_np(frame)
        boxes = np.array(boxes).reshape(-1, 4) if boxes is not None and len(boxes) > 0 else np.zeros((0, 4))
        
        # Filtrar detecciones por confianza mínima
        detections = []
        for i in range(len(boxes)):
            if float(scores[i]) < MIN_CONFIDENCE:
                continue
                
            x1, y1, x2, y2 = map(int, boxes[i])
            w_box, h_box = x2 - x1, y2 - y1
            if w_box <= 0 or h_box <= 0:
                continue
            detections.append([[x1, y1, w_box, h_box], float(scores[i]), int(labels[i])])

        # --- Tracking de objetos ---
        tracks = tracker.update_tracks(detections, frame=frame)
        display = frame.copy()
        
        # --- Dibujar ROIs ---
        for roi in rois:
            color_idx = (roi["id"] - 1) % len(roi_colors)
            roi_color = roi_colors[color_idx]
            
            # Rectángulo de ROI
            cv2.rectangle(
                display,
                (roi["x1"], roi["y1"]),
                (roi["x2"], roi["y2"]),
                roi_color,
                3
            )
            
            # Etiqueta de ROI con fondo
            label = f"ROI {roi['id']}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(
                display,
                (roi["x1"], roi["y1"] - label_h - 10),
                (roi["x1"] + label_w + 10, roi["y1"]),
                roi_color,
                -1
            )
            cv2.putText(
                display, label,
                (roi["x1"] + 5, roi["y1"] - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )

        # --- Procesar tracks confirmados ---
        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            class_id = track.get_det_class()
            l, t, r, b = map(int, track.to_ltrb())
            cx, cy = int((l + r) / 2), int((t + b) / 2)
            det_score = track.det_conf if track.det_conf is not None else 0.0
            
            # Conteo por ROI
            for roi in rois:
                inside = (roi["x1"] <= cx <= roi["x2"] and roi["y1"] <= cy <= roi["y2"])
                if inside and track_id not in counted_ids[roi["id"]]:
                    counted_ids[roi["id"]].add(track_id)
                    counts[roi["id"]][class_id] += 1
            
            # Dibujar bounding boxes
            color = COLORS.get(class_id, COLORS.get(99, (255, 255, 255)))
            cv2.rectangle(display, (l, t), (r, b), color, BOX_THICKNESS)
            
            label_text = f"{CLASS_NAMES.get(class_id,'?')}:ID{track_id} C:{det_score:.2f}"
            cv2.putText(
                display, label_text, (l, t - 8),
                cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE, color, TEXT_THICKNESS
            )

        # --- Dibujar HUD (panel de conteo) ---
        panel_width = 280
        panel_height = len(rois) * (20 + len(CLASS_NAMES) * 22 + 15) + 30
        
        # Fondo semi-transparente
        overlay = display.copy()
        cv2.rectangle(overlay, (5, 5), (panel_width, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)
        
        # Título del panel
        cv2.putText(
            display, "CONTEO VEHICULAR", (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )
        cv2.line(display, (15, 35), (panel_width - 10, 35), (255, 255, 255), 1)
        
        # Contadores por ROI
        y = 55
        for roi in rois:
            color_idx = (roi['id'] - 1) % len(roi_colors)
            roi_color = roi_colors[color_idx]
            
            cv2.putText(
                display, f"ROI {roi['id']}", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, roi_color, 2
            )
            y += 25
            
            # Contadores por clase vehicular
            for cid, name in CLASS_NAMES.items():
                count = counts[roi['id']][cid]
                icon = {'Auto': 'A', 'Autobus': 'B', 'Camioneta': 'C', 'Moto': 'M'}.get(name, '?')
                
                cv2.putText(
                    display, f" [{icon}] {name}:", (25, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
                )
                cv2.putText(
                    display, f"{count}", (200, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS.get(cid, COLORS.get(99)), 2
                )
                y += 22
            y += 15
        
        # Escribir frame al video de salida
        writer.write(display)
        
        # Actualizar progreso cada 30 frames
        if processed_frames % 30 == 0 or processed_frames == total_frames:
            progress_percentage = int((processed_frames / total_frames) * 100) if total_frames > 0 else 0
            with open(progress_path, 'w') as f:
                json.dump({
                    "progress": progress_percentage,
                    "status": "processing",
                    "processed_frames": processed_frames,
                    "total_frames": total_frames
                }, f)

    # ========================================================================
    # LIMPIEZA Y CONVERSIÓN DE VIDEO
    # ========================================================================
    
    writer.release()
    cap.release()
    
    # Convertir AVI a MP4 usando FFmpeg
    try:
        print(f"🔄 Convirtiendo a MP4 compatible con navegadores...")
        subprocess.run([
            "ffmpeg", "-y",
            "-i", str(temp_avi_path),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            str(output_video_path)
        ], check=True, capture_output=True)
        
        temp_avi_path.unlink(missing_ok=True)
        print(f"✅ Video convertido exitosamente a MP4")
        
    except subprocess.CalledProcessError as e:
        print(f"⚠️ Error al convertir con FFmpeg: {e.stderr.decode()}")
        temp_avi_path.rename(output_video_path)
        
    except FileNotFoundError:
        print(f"⚠️ FFmpeg no encontrado, usando AVI directamente")
        temp_avi_path.rename(output_video_path)
    
    # ========================================================================
    # GENERACIÓN DE ESTADÍSTICAS
    # ========================================================================
    
    final_stats = {}
    for roi_id, class_counts in counts.items():
        roi_stats = {
            "roi_id": roi_id,
            "total_vehicles": sum(class_counts.values()),
            "class_counts": {CLASS_NAMES[cid]: count for cid, count in class_counts.items()}
        }
        final_stats[roi_id] = roi_stats

    # Guardar estadísticas en JSON
    with open(stats_path, 'w') as f:
        json.dump(final_stats, f, indent=4)
    
    # Marcar progreso como completado
    with open(progress_path, 'w') as f:
        json.dump({"progress": 100, "status": "completed"}, f)
        
    print(f"✅ Análisis completado. Video: {output_video_path.name}, Stats: {stats_path.name}")

    return {
        "output_video_path": str(output_video_path),
        "stats_json_path": str(stats_path),
        "stats_data": final_stats,
        "progress_path": str(progress_path)
    }