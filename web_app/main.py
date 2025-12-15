"""
Aplicación FastAPI para análisis de tráfico vehicular con RF-DETR.
Permite subir videos, definir ROIs y obtener estadísticas de conteo vehicular.
"""

from fastapi import FastAPI, File, UploadFile, BackgroundTasks, HTTPException, Form, Request
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pathlib import Path
from pydantic import BaseModel
from typing import List
import shutil
import json
import uuid

# Configuración de directorios
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = Path("uploaded_videos")
PROCESSED_DIR = BASE_DIR / "processed_results"

# Crear directorios si no existen
UPLOAD_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)

# Configuración de FastAPI
app = FastAPI(title="Traffic Analyzer API", version="1.0.0")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# ============================================================================
# MODELOS PYDANTIC
# ============================================================================

class RoiCoordinates(BaseModel):
    """Modelo para coordenadas de Región de Interés."""
    x1: int
    y1: int
    x2: int
    y2: int


# ============================================================================
# FUNCIÓN DE PROCESAMIENTO EN SEGUNDO PLANO
# ============================================================================

def run_processing_task(video_path: Path, rois: List[dict]) -> None:
    """
    Ejecuta el análisis de tráfico en segundo plano.
    
    Args:
        video_path: Ruta al archivo de video a procesar
        rois: Lista de diccionarios con ROIs definidas
    """
    import sys
    
    # Añadir directorio src/ al PYTHONPATH
    src_dir = Path(__file__).resolve().parent.parent / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    
    from src.traffic_analyzer import process_video_for_web
    
    # Ejecutar análisis (los resultados se guardan en UPLOAD_DIR)
    process_video_for_web(video_path, rois)


# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    """Endpoint principal que sirve la interfaz web."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/analyze/")
async def analyze_video(
    background_tasks: BackgroundTasks,
    video_file: UploadFile = File(...),
    rois_data: str = Form(...)
):
    """
    Inicia el análisis de tráfico para un video subido.
    
    Args:
        background_tasks: Gestor de tareas en segundo plano de FastAPI
        video_file: Archivo de video subido
        rois_data: String JSON con las ROIs definidas
        
    Returns:
        JSON con el estado del procesamiento y el ID del video
    """
    try:
        # Validar y parsear ROIs
        rois_list = json.loads(rois_data)
        if not isinstance(rois_list, list) or not all(isinstance(r, dict) for r in rois_list):
            raise ValueError("ROIs data is not a valid list of dictionaries.")

        # Asignar IDs a las ROIs
        rois = [{"id": i + 1, **r} for i, r in enumerate(rois_list)]

        # Guardar video con nombre único
        unique_prefix = uuid.uuid4().hex
        video_id = f"{unique_prefix}_{video_file.filename}"
        video_path = UPLOAD_DIR / video_id

        with video_path.open("wb") as buffer:
            shutil.copyfileobj(video_file.file, buffer)

        # Ejecutar análisis en segundo plano
        background_tasks.add_task(run_processing_task, video_path, rois)

        return JSONResponse(
            content={
                "message": "Análisis iniciado en segundo plano.",
                "status": "PROCESSING",
                "video_id": video_id
            }
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en la entrada de datos: {e}")


@app.get("/results/{video_id}/")
async def get_results(video_id: str):
    """
    Obtiene los resultados del análisis de un video.
    
    Args:
        video_id: Identificador único del video procesado
        
    Returns:
        JSON con las estadísticas y URL del video procesado, o 202 si aún está procesando
    """
    output_video_name = f"processed_{video_id}"
    stats_file_name = f"stats_{Path(video_id).stem}.json"

    output_video_path = UPLOAD_DIR / output_video_name
    stats_file_path = UPLOAD_DIR / stats_file_name

    # Verificar si los archivos están listos
    if not output_video_path.exists() or not stats_file_path.exists():
        return JSONResponse(
            status_code=202,
            content={"message": "Procesando... Inténtalo de nuevo en unos segundos."}
        )

    # Cargar estadísticas
    with open(stats_file_path, 'r') as f:
        stats_data = json.load(f)

    return {
        "status": "COMPLETED",
        "stats": stats_data,
        "video_url": f"/video/{output_video_name}"
    }


@app.get("/video/{filename}")
async def get_video_file(filename: str):
    """
    Sirve un archivo de video procesado.
    
    Args:
        filename: Nombre del archivo de video
        
    Returns:
        FileResponse con el video en formato MP4
    """
    # Buscar en UPLOAD_DIR primero
    video_path = UPLOAD_DIR / filename
    
    # Fallback a PROCESSED_DIR
    if not video_path.exists():
        video_path = PROCESSED_DIR / filename

    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video no encontrado.")

    return FileResponse(video_path, media_type="video/mp4")


@app.get("/progress/{video_id}/")
async def get_progress(video_id: str):
    """
    Obtiene el progreso del análisis en tiempo real.
    
    Args:
        video_id: Identificador único del video
        
    Returns:
        JSON con el porcentaje de progreso y estado
    """
    progress_file_name = f"progress_{Path(video_id).stem}.json"
    progress_file_path = UPLOAD_DIR / progress_file_name
    
    # Fallback a PROCESSED_DIR
    if not progress_file_path.exists():
        progress_file_path = PROCESSED_DIR / progress_file_name
    
    if not progress_file_path.exists():
        return JSONResponse(
            status_code=404,
            content={"error": "Archivo de progreso no encontrado"}
        )
    
    try:
        with open(progress_file_path, 'r') as f:
            progress_data = json.load(f)
        return progress_data
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )