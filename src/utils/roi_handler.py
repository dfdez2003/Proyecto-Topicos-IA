"""
Módulo para manejo de Regiones de Interés (ROI) mediante interfaz gráfica.
Permite al usuario dibujar múltiples ROIs en el primer frame de un video.
"""

import cv2

# Variables de estado globales para el callback del mouse
current_start = None
current_end = None
drawing = False
roi_counter = 1
rois_list = []


def mouse_callback(event, x, y, flags, param):
    """
    Callback para manejar eventos del mouse durante la selección de ROIs.
    
    Args:
        event: Tipo de evento del mouse (click, movimiento, etc.)
        x: Coordenada x del cursor
        y: Coordenada y del cursor
        flags: Flags adicionales de OpenCV
        param: Parámetros adicionales (no usado)
    """
    global current_start, current_end, drawing
    
    if event == cv2.EVENT_LBUTTONDOWN:
        current_start = (x, y)
        current_end = (x, y)
        drawing = True
        
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        current_end = (x, y)
        
    elif event == cv2.EVENT_LBUTTONUP:
        current_end = (x, y)
        drawing = False


def get_multi_roi(cap):
    """
    Permite al usuario dibujar múltiples ROIs en el primer frame del video.
    
    Args:
        cap: VideoCapture de OpenCV
        
    Returns:
        Lista de diccionarios con ROIs [{id, x1, y1, x2, y2}, ...]
        
    Controles:
        - Click y arrastrar: Dibujar ROI
        - ENTER: Confirmar ROI actual
        - ESPACIO: Terminar selección
        - ESC: Salir del programa
    """
    global current_start, current_end, roi_counter, rois_list
    
    ret, first_frame = cap.read()
    if not ret:
        return []

    rois_list = []
    roi_counter = 1
    
    cv2.namedWindow("Selecciona ROIs")
    cv2.setMouseCallback("Selecciona ROIs", mouse_callback)

    print("\n🖱️  Dibuja ROIs con el mouse:")
    print("   ENTER: Confirmar ROI actual")
    print("   ESPACIO: Terminar selección")
    print("   ESC: Salir")

    while True:
        temp = first_frame.copy()

        # Dibujar ROIs ya confirmadas
        for roi in rois_list:
            cv2.rectangle(
                temp,
                (roi["x1"], roi["y1"]),
                (roi["x2"], roi["y2"]),
                (0, 255, 255),
                2
            )
            cv2.putText(
                temp,
                f"ROI {roi['id']}",
                (roi["x1"], roi["y1"] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )
        
        # Dibujar ROI actual siendo dibujada
        if current_start and current_end:
            cv2.rectangle(temp, current_start, current_end, (0, 200, 0), 2)

        cv2.imshow("Selecciona ROIs", temp)
        key = cv2.waitKey(1)

        if key == 13 and current_start and current_end:  # ENTER
            x1, y1 = current_start
            x2, y2 = current_end
            rois_list.append({
                "id": roi_counter,
                "x1": min(x1, x2),
                "y1": min(y1, y2),
                "x2": max(x1, x2),
                "y2": max(y1, y2),
            })
            roi_counter += 1
            current_start = None
            current_end = None

        elif key == 32:  # ESPACIO
            break

        elif key == 27:  # ESC
            exit()
    
    cv2.destroyWindow("Selecciona ROIs")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Rebobinar video
    return rois_list