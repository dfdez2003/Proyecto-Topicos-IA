# RF-DETR - Modelado Modular

Estructura organizada con scripts modulares para exportación e inferencia de modelos RF-DETR con ONNX.

## Estructura

```
rf-detr/
├── exportacion/          # Scripts para exportar modelos a ONNX
│   ├── exportacion.py           # Export rápido (Nano)
│   ├── exportacion_small.py     # Export para Small
│   ├── exportacion_flexible.py  # Export flexible (Nano/Small/Medium/Base/Large)
│   ├── export.py                # Export CLI profesional
│   └── README.md
│
└── inferencia/           # Scripts para ejecutar inferencia con ONNX
    ├── rfdetr_onnx.py           # Módulo core (clase RFDETR_ONNX)
    ├── inference.py             # CLI estándar
    ├── painferir.py             # Demo con timing
    └── README.md
```

## Flujo de Uso

### 1. Exportación (una sola vez)

```bash
cd exportacion/

# Opción A: Export simple
python exportacion.py

# Opción B: Export flexible (recomendado)
python exportacion_flexible.py

# Opción C: Export CLI (mejor control)
python export.py --checkpoint carros_y_engomado.pt
```

Resultado: `modelo.onnx`

### 2. Inferencia (uso frecuente)

```bash
cd ../inferencia/

# Inferencia estándar
python inference.py --model ../exportacion/output/modelo.onnx --image imagen.jpg

# Con parámetros personalizados
python inference.py \
  --model modelo.onnx \
  --image imagen.jpg \
  --output resultado.jpg \
  --threshold 0.6 \
  --max_number_boxes 100
```

Resultado: `resultado.jpg`

## Importar en tu Código

```python
# Dentro de la carpeta inferencia/
from rfdetr_onnx import RFDETR_ONNX

model = RFDETR_ONNX("modelo.onnx")
scores, labels, boxes, masks = model.predict("imagen.jpg")
model.save_detections("imagen.jpg", boxes, labels, masks, "salida.jpg")
```

## Características Principales

### Exportación
- ✓ Detección automática del tipo de modelo
- ✓ Simplificación ONNX integrada
- ✓ Opset 16 (compatible Jetson Nano)
- ✓ Verificación automática del modelo
- ✓ Información de entrada/salida

### Inferencia
- ✓ Pre-procesamiento con letterbox
- ✓ Post-procesamiento automático
- ✓ NMS (Non-Maximum Suppression)
- ✓ Soporte para máscaras de segmentación
- ✓ URLs de imágenes soportadas
- ✓ Visualización automática

## Requisitos

```bash
# Para exportación
pip install torch rfdetr onnx onnxruntime onnxsim

# Para inferencia
pip install onnxruntime pillow numpy opencv-python requests
```

## Modelos Soportados

- RF-DETR Nano (384x384)
- RF-DETR Small (512x512)
- RF-DETR Medium (576x576)
- RF-DETR Base (560x560)
- RF-DETR Large (560x560)
- RF-DETR with Segmentation

## Ventajas de ONNX

- ✓ Modelos 5-10x más pequeños
- ✓ Inferencia más rápida
- ✓ Compatible con múltiples plataformas
- ✓ Optimizado para edge devices (Jetson Nano)
- ✓ Mejor portabilidad

## Ejemplos

### Export y guardar
```bash
cd exportacion
python export.py --checkpoint FAR_SIGNALS2.pt --model-name mi_modelo.onnx
```

### Inferencia batch
```bash
cd inferencia
for img in *.jpg; do
  python inference.py --model modelo.onnx --image "$img" --output "out_$img"
done
```

### Usar en Jetson Nano
```bash
# Copiar modelo y script
scp inferencia/inference.py jetson:/path/to/project/
scp exportacion/output/modelo.onnx jetson:/path/to/project/

# En Jetson
ssh jetson
cd /path/to/project
python inference.py --model modelo.onnx --image imagen.jpg
```

## Notas Importantes

- Los checkpoints `.pt` deben tener los meta-datos de configuración
- El modelo ONNX hereda la resolución del checkpoint
- Se recomienda usar `export.py` para máxima compatibilidad
- Las máscaras están disponibles en modelos con segmentación
- NMS está configurado con IoU threshold 0.5 por clase

## Documentación Adicional

- Ver `exportacion/README.md` para más detalles de export
- Ver `inferencia/README.md` para más detalles de inferencia
