"""
Módulo RF-DETR ONNX para detección de objetos.

Basado en RF-DETR de Roboflow (Apache License 2.0)
Adaptado por PierreMarieCurie (MIT License)
"""

import io
import os
import random
import requests

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont, ImageOps

# Constantes
DEFAULT_CONFIDENCE_THRESHOLD = 0.3
DEFAULT_MAX_NUMBER_BOXES = 300


# ============================================================================
# FUNCIONES AUXILIARES
# ============================================================================

def open_image(path: str) -> Image.Image:
    """
    Abre una imagen desde una ruta local o URL.
    
    Args:
        path: Ruta local o URL de la imagen
        
    Returns:
        PIL Image
    """
    if path.startswith('http://') or path.startswith('https://'):
        img = Image.open(io.BytesIO(requests.get(path).content))
    else:
        if os.path.exists(path):
            img = Image.open(path)
        else:
            raise FileNotFoundError(f"The file {path} does not exist.")
    return img


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Función de activación sigmoid."""
    return 1 / (1 + np.exp(-x))


def box_cxcywh_to_xyxyn(x: np.ndarray) -> np.ndarray:
    """
    Convierte formato de bounding box de (cx, cy, w, h) a (x1, y1, x2, y2).
    
    Args:
        x: Array con formato [cx, cy, w, h]
        
    Returns:
        Array con formato [x1, y1, x2, y2]
    """
    cx, cy, w, h = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    xmin = cx - w / 2
    ymin = cy - h / 2
    xmax = cx + w / 2
    ymax = cy + h / 2
    return np.stack([xmin, ymin, xmax, ymax], axis=-1)


# ============================================================================
# CLASE PRINCIPAL RF-DETR
# ============================================================================

class RFDETR_ONNX:
    """Wrapper para modelo RF-DETR en formato ONNX."""
    
    # Constantes de normalización ImageNet
    MEANS = [0.485, 0.456, 0.406]
    STDS = [0.229, 0.224, 0.225]
    
    @staticmethod
    def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> list:
        """
        Non-Maximum Suppression para filtrar detecciones solapadas.
        
        Args:
            boxes: Array [N, 4] con formato (x1, y1, x2, y2)
            scores: Array [N] con scores de confianza
            iou_threshold: Umbral de IoU para considerar solapamiento
            
        Returns:
            Lista de índices de cajas seleccionadas
        """
        if len(boxes) == 0:
            return []
            
        boxes = boxes.astype(np.float32)
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep = []
        
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            
            inds = np.where(ovr <= iou_threshold)[0]
            order = order[inds + 1]
            
        return keep

    def __init__(self, onnx_model_path: str, class_names: dict = None):
        """
        Inicializa el modelo RF-DETR ONNX.
        
        Args:
            onnx_model_path: Ruta al archivo ONNX del modelo
            class_names: Diccionario opcional {id: nombre} de clases
        """
        try:
            self.ort_session = ort.InferenceSession(onnx_model_path)
            
            input_info = self.ort_session.get_inputs()[0]
            self.input_height, self.input_width = input_info.shape[2:]
            
            self.class_names = class_names if class_names is not None else {}
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to load ONNX model from '{onnx_model_path}'. "
                f"Ensure the path is correct and the model is a valid ONNX file."
            ) from e

    def _letterbox_resize(self, image: Image.Image, target_size: tuple) -> Image.Image:
        """
        Redimensiona imagen con método letterbox (mantiene aspect ratio con padding).
        
        Args:
            image: Imagen PIL
            target_size: Tupla (width, height) objetivo
            
        Returns:
            Imagen PIL redimensionada con letterbox
        """
        scale = min(target_size[0] / image.size[0], target_size[1] / image.size[1])
        
        new_w = int(image.size[0] * scale)
        new_h = int(image.size[1] * scale)
        
        resized = image.resize((new_w, new_h), Image.BOX)
        
        letterbox_img = Image.new('RGB', target_size, (0, 0, 0))
        
        paste_x = (target_size[0] - new_w) // 2
        paste_y = (target_size[1] - new_h) // 2
        
        letterbox_img.paste(resized, (paste_x, paste_y))
        
        # Guardar información para post-procesamiento
        self._last_letterbox_info = {
            'scale': scale,
            'paste_x': paste_x,
            'paste_y': paste_y,
            'new_w': new_w,
            'new_h': new_h
        }
        
        return letterbox_img

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        """
        Preprocesa imagen para inferencia.
        
        Args:
            image: Imagen PIL en formato RGB
            
        Returns:
            Array numpy preprocesado para el modelo
        """
        image = self._letterbox_resize(image, (self.input_width, self.input_height))
        image = np.array(image).astype(np.float32) / 255.0
        image = ((image - self.MEANS) / self.STDS).astype(np.float32)
        image = np.transpose(image, (2, 0, 1))
        image = np.expand_dims(image, axis=0)
        return image

    def _post_process(
        self,
        outputs: tuple,
        origin_height: int,
        origin_width: int,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        max_number_boxes: int = DEFAULT_MAX_NUMBER_BOXES
    ) -> tuple:
        """
        Post-procesa salidas del modelo para extraer bounding boxes e información de clases.
        
        Args:
            outputs: Salidas del modelo ONNX
            origin_height: Altura de la imagen original
            origin_width: Ancho de la imagen original
            confidence_threshold: Umbral mínimo de confianza
            max_number_boxes: Número máximo de detecciones
            
        Returns:
            Tupla (scores, labels, boxes, masks)
        """
        masks = outputs[2] if len(outputs) == 3 else None
        
        prob = sigmoid(outputs[1])
        
        scores = np.max(prob, axis=2).squeeze()
        labels = np.argmax(prob, axis=2).squeeze()
        sorted_idx = np.argsort(scores)[::-1]
        scores = scores[sorted_idx][:max_number_boxes]
        labels = labels[sorted_idx][:max_number_boxes]
        boxes = outputs[0].squeeze()[sorted_idx][:max_number_boxes]
        
        if masks is not None:
            masks = masks.squeeze()[sorted_idx][:max_number_boxes]
        
        boxes = box_cxcywh_to_xyxyn(boxes)
        boxes[..., [0, 2]] *= self.input_width
        boxes[..., [1, 3]] *= self.input_height
        
        # Ajustar por letterbox padding
        if hasattr(self, '_last_letterbox_info'):
            info = self._last_letterbox_info
            boxes[..., [0, 2]] -= info['paste_x']
            boxes[..., [1, 3]] -= info['paste_y']
            boxes[..., [0, 2]] /= info['scale']
            boxes[..., [1, 3]] /= info['scale']
        else:
            boxes[..., [0, 2]] *= (origin_width / self.input_width)
            boxes[..., [1, 3]] *= (origin_height / self.input_height)
        
        # Redimensionar máscaras si existen
        if masks is not None:
            new_w, new_h = origin_width, origin_height
            masks = np.stack([
                np.array(Image.fromarray(img).resize((new_w, new_h)))
                for img in masks
            ], axis=0)
            masks = (masks > 0).astype(np.uint8) * 255
        
        # Filtrar por umbral de confianza
        confidence_mask = scores > confidence_threshold
        scores = scores[confidence_mask]
        labels = labels[confidence_mask]
        boxes = boxes[confidence_mask]
        if masks is not None:
            masks = masks[confidence_mask]

        # Aplicar NMS por clase
        final_scores = []
        final_labels = []
        final_boxes = []
        final_masks = [] if masks is not None else None
        
        unique_labels = np.unique(labels)
        for cls in unique_labels:
            idxs = np.where(labels == cls)[0]
            if len(idxs) == 0:
                continue
                
            cls_boxes = boxes[idxs]
            cls_scores = scores[idxs]
            keep = self.nms(cls_boxes, cls_scores, iou_threshold=0.5)
            
            for k in keep:
                final_scores.append(cls_scores[k])
                final_labels.append(cls)
                final_boxes.append(cls_boxes[k])
                if masks is not None:
                    final_masks.append(masks[idxs[k]])

        final_scores = np.array(final_scores) if final_scores else np.array([])
        final_labels = np.array(final_labels) if final_labels else np.array([])
        final_boxes = np.array(final_boxes) if final_boxes else np.array([])
        final_masks = np.array(final_masks) if final_masks else None

        return final_scores, final_labels, final_boxes, final_masks

    def predict(
        self,
        image_path: str,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        max_number_boxes: int = DEFAULT_MAX_NUMBER_BOXES
    ) -> tuple:
        """
        Ejecuta inferencia desde una ruta de imagen.
        
        Args:
            image_path: Ruta a la imagen o URL
            confidence_threshold: Umbral mínimo de confianza
            max_number_boxes: Número máximo de detecciones
            
        Returns:
            Tupla (scores, labels, boxes, masks)
        """
        image = open_image(image_path).convert('RGB')
        origin_width, origin_height = image.size
        
        input_image = self._preprocess(image)
        input_name = self.ort_session.get_inputs()[0].name
        outputs = self.ort_session.run(None, {input_name: input_image})
        
        return self._post_process(outputs, origin_height, origin_width, confidence_threshold, max_number_boxes)
    
    def predict_from_pil(
        self,
        pil_image: Image.Image,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        max_number_boxes: int = DEFAULT_MAX_NUMBER_BOXES
    ) -> tuple:
        """
        Ejecuta inferencia desde una imagen PIL.
        
        Args:
            pil_image: Imagen PIL en formato RGB
            confidence_threshold: Umbral mínimo de confianza
            max_number_boxes: Número máximo de detecciones
            
        Returns:
            Tupla (scores, labels, boxes, masks)
        """
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        origin_width, origin_height = pil_image.size
        
        input_image = self._preprocess(pil_image)
        input_name = self.ort_session.get_inputs()[0].name
        outputs = self.ort_session.run(None, {input_name: input_image})
        
        return self._post_process(outputs, origin_height, origin_width, confidence_threshold, max_number_boxes)

    def save_detections(
        self,
        image_path: str,
        boxes: np.ndarray,
        labels: np.ndarray,
        masks: np.ndarray,
        save_image_path: str,
        scores: np.ndarray = None
    ) -> None:
        """
        Dibuja bounding boxes, máscaras y etiquetas en la imagen y la guarda.
        
        Args:
            image_path: Ruta a la imagen original
            boxes: Array de bounding boxes
            labels: Array de etiquetas de clase
            masks: Array de máscaras (puede ser None)
            save_image_path: Ruta donde guardar la imagen con detecciones
            scores: Array opcional de scores de confianza
        """
        base = open_image(image_path).convert("RGBA")
        result = base.copy()

        # Generar colores para cada clase
        label_colors = {
            label: (
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255),
                100
            )
            for label in np.unique(labels)
        }

        # Dibujar máscaras
        if masks is not None:
            for i in range(masks.shape[0]):
                label = labels[i]
                color = label_colors[label]

                mask_overlay = Image.fromarray(masks[i]).convert("L")
                mask_overlay = ImageOps.autocontrast(mask_overlay)
                overlay_color = Image.new("RGBA", base.size, color)
                overlay_masked = Image.new("RGBA", base.size)
                overlay_masked.paste(overlay_color, (0, 0), mask_overlay)
                result = Image.alpha_composite(result, overlay_masked)

        # Preparar para dibujar boxes y texto
        result_rgb = result.convert("RGB")
        draw = ImageDraw.Draw(result_rgb)
        
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size=20)
        except:
            font = ImageFont.load_default()

        # Dibujar bounding boxes
        n_boxes = len(boxes) if boxes is not None else 0
        n_labels = len(labels) if labels is not None else 0
        n_scores = len(scores) if scores is not None else n_boxes
        n = min(n_boxes, n_labels, n_scores)
        
        for i in range(n):
            box = boxes[i].astype(int)
            label_id = labels[i]
            class_name = self.class_names.get(label_id, f"Clase {label_id}")
            box_color = tuple(label_colors.get(label_id, (255, 0, 0)))
            
            draw.rectangle(box.tolist(), outline=box_color, width=4)

            text_x = box[0] + 5
            text_y = box[1] + 5
            
            if scores is not None and i < len(scores):
                text = f"{class_name} | Conf: {scores[i]:.4f}"
            else:
                text = class_name
                
            draw.text((text_x, text_y), text, fill=box_color, font=font)

        result_rgb.save(save_image_path)

    def predict_from_np(
        self,
        np_image: np.ndarray,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        max_number_boxes: int = DEFAULT_MAX_NUMBER_BOXES
    ) -> tuple:
        """
        Ejecuta inferencia desde un array NumPy (frame de OpenCV).
        
        Args:
            np_image: Array NumPy (H, W, C) en formato BGR
            confidence_threshold: Umbral mínimo de confianza
            max_number_boxes: Número máximo de detecciones
            
        Returns:
            Tupla (scores, labels, boxes, masks)
        """
        rgb_image = cv2.cvtColor(np_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        
        origin_width, origin_height = pil_image.size
        
        input_image = self._preprocess(pil_image)
        input_name = self.ort_session.get_inputs()[0].name
        outputs = self.ort_session.run(None, {input_name: input_image})
        
        return self._post_process(outputs, origin_height, origin_width, confidence_threshold, max_number_boxes)