"""
Modelos Pydantic para la API de análisis de tráfico.
"""

from pydantic import BaseModel
from typing import Dict


class RoiCoordinates(BaseModel):
    """Modelo para coordenadas de una Región de Interés."""
    x1: int
    y1: int
    x2: int
    y2: int


class RoiStatistics(BaseModel):
    """Modelo para estadísticas de conteo vehicular en una ROI."""
    roi_id: int
    class_counts: Dict[str, int]  # {"Auto": 5, "Moto": 2, ...}

