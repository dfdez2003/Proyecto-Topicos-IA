"""
Configuración global para el sistema de análisis de tráfico vehicular.
"""

# ============================================================================
# RUTAS DE ARCHIVOS
# ============================================================================

MODEL_PATH = '/home/diegofernandezmontalvo/Documentos/topicos/Topicos_ProyectoFinal/Proyecto_rf-detr_modularweb/model/inference_model.onnx'

# ============================================================================
# CLASES VEHICULARES
# ============================================================================

CLASS_NAMES = {
    1: "Auto",
    2: "Autobus",
    3: "Camioneta",
    4: "Moto",
}

# ============================================================================
# COLORES PARA VISUALIZACIÓN (formato BGR)
# ============================================================================

COLORS = {
    1: (35, 200, 200),    # Auto - Turquesa
    2: (30, 60, 230),     # Autobus - Azul
    3: (30, 165, 255),    # Camioneta - Naranja
    4: (200, 30, 30),     # Moto - Rojo
    99: (255, 255, 255)   # Color por defecto
}

# ============================================================================
# CONFIGURACIÓN DE TRACKING (DeepSORT)
# ============================================================================

TRACKER_CONFIG = {
    "max_age": 25,               # Frames máximos sin detección antes de eliminar track
    "n_init": 5,                 # Detecciones consecutivas para confirmar track
    "max_cosine_distance": 0.2,  # Umbral de similitud para asociación
    "embedder": "mobilenet",
    "half": True,
    "bgr": True,
}

# ============================================================================
# PARÁMETROS DE DETECCIÓN
# ============================================================================

MIN_CONFIDENCE = 0.3  # Umbral mínimo de confianza para aceptar detecciones

# ============================================================================
# CONSTANTES DE VISUALIZACIÓN
# ============================================================================

BOX_THICKNESS = 2     # Grosor de bounding boxes
TEXT_SCALE = 0.5      # Escala del texto
TEXT_THICKNESS = 2    # Grosor del texto