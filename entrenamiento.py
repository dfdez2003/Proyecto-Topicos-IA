"""
===============================================================================
                    SCRIPT DE ENTRENAMIENTO RT-DETR
              Real-Time Detection Transformer para Detección Vehicular
===============================================================================


Arquitectura: RT-DETR (Real-Time DETR)
Framework: PyTorch + Ultralytics
Dataset: Imágenes de tráfico vehicular anotadas en formato YOLO/COCO
Clases: 4 (Auto, Autobus, Camioneta, Moto)

===============================================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from pathlib import Path
import yaml
import numpy as np
import cv2
from PIL import Image
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURACIÓN DEL ENTRENAMIENTO
# ============================================================================

class TrainingConfig:
    """Configuración centralizada para el entrenamiento"""
    
    # Rutas del dataset
    DATASET_ROOT = Path("./dataset")
    TRAIN_IMAGES = DATASET_ROOT / "images" / "train"
    TRAIN_LABELS = DATASET_ROOT / "labels" / "train"
    VAL_IMAGES = DATASET_ROOT / "images" / "val"
    VAL_LABELS = DATASET_ROOT / "labels" / "val"
    
    # Clases del modelo
    CLASS_NAMES = {
        0: "Auto",
        1: "Autobus", 
        2: "Camioneta",
        3: "Moto"
    }
    NUM_CLASSES = 4
    
    # Hiperparámetros del modelo
    INPUT_SIZE = (640, 640)  # Tamaño de entrada (H, W)
    BACKBONE = "resnet50"     # Backbone: resnet50, resnet101, etc.
    NUM_QUERIES = 300         # Número de queries del transformer
    NUM_ENCODER_LAYERS = 6
    NUM_DECODER_LAYERS = 6
    DIM_FEEDFORWARD = 2048
    HIDDEN_DIM = 256
    DROPOUT = 0.1
    NHEADS = 8
    
    # Hiperparámetros de entrenamiento
    BATCH_SIZE = 8
    NUM_EPOCHS = 100
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    LR_DROP = 50  # Epoch donde reducir learning rate
    
    # Loss weights
    WEIGHT_LOSS_CLASS = 1.0
    WEIGHT_LOSS_BBOX = 5.0
    WEIGHT_LOSS_GIOU = 2.0
    
    # Data augmentation
    AUGMENTATION = True
    HORIZONTAL_FLIP_PROB = 0.5
    COLOR_JITTER = True
    
    # Entrenamiento
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_WORKERS = 4
    SAVE_CHECKPOINT_EVERY = 10  # Epochs
    EARLY_STOPPING_PATIENCE = 15
    
    # Paths de salida
    OUTPUT_DIR = Path("./outputs")
    CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
    LOGS_DIR = OUTPUT_DIR / "logs"
    
    @classmethod
    def create_dirs(cls):
        """Crear directorios necesarios"""
        cls.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        cls.LOGS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# DATASET PERSONALIZADO
# ============================================================================

class VehicleDetectionDataset(Dataset):
    """
    Dataset personalizado para detección de vehículos.
    Espera anotaciones en formato YOLO (.txt):
    <class_id> <x_center> <y_center> <width> <height>
    
    Donde las coordenadas están normalizadas (0-1).
    """
    
    def __init__(self, image_dir, label_dir, transform=None, augment=False):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.transform = transform
        self.augment = augment
        
        # Obtener lista de imágenes
        self.image_files = sorted(list(self.image_dir.glob("*.jpg"))) + \
                           sorted(list(self.image_dir.glob("*.png")))
        
        print(f"📂 Cargado dataset: {len(self.image_files)} imágenes")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Cargar imagen
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert("RGB")
        orig_w, orig_h = image.size
        
        # Cargar anotaciones
        label_path = self.label_dir / (img_path.stem + ".txt")
        boxes, labels = self._load_annotations(label_path, orig_w, orig_h)
        
        # Aplicar transformaciones
        if self.transform:
            image = self.transform(image)
        
        # Convertir a tensores
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        
        # Target dict (formato DETR)
        target = {
            'boxes': boxes,      # [N, 4] en formato cx, cy, w, h normalizado
            'labels': labels,    # [N] class ids
            'orig_size': torch.tensor([orig_h, orig_w]),
            'size': torch.tensor([TrainingConfig.INPUT_SIZE[0], 
                                 TrainingConfig.INPUT_SIZE[1]])
        }
        
        return image, target
    
    def _load_annotations(self, label_path, img_w, img_h):
        """Cargar anotaciones desde archivo YOLO format"""
        boxes = []
        labels = []
        
        if not label_path.exists():
            # Imagen sin anotaciones (negativa)
            return np.array([]), np.array([])
        
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                
                class_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])
                
                # Ya están normalizados en formato YOLO
                boxes.append([cx, cy, w, h])
                labels.append(class_id)
        
        return np.array(boxes), np.array(labels)


# ============================================================================
# DATA AUGMENTATION
# ============================================================================

def get_transforms(augment=False):
    """
    Obtener transformaciones para las imágenes.
    """
    transforms = []
    
    # Resize a tamaño fijo
    transforms.append(T.Resize(TrainingConfig.INPUT_SIZE))
    
    if augment:
        # Augmentations para entrenamiento
        transforms.extend([
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            T.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
        ])
    
    # Normalización (ImageNet stats)
    transforms.extend([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return T.Compose(transforms)


# ============================================================================
# MODELO RT-DETR (SIMPLIFICADO)
# ============================================================================

class SimplifiedRTDETR(nn.Module):
    """
    Versión simplificada de RT-DETR para propósitos educativos.
    
    Arquitectura real de RT-DETR es más compleja e incluye:
    - Backbone (ResNet/ResNeXt con FPN)
    - Transformer Encoder-Decoder
    - Detection heads
    - Múltiples optimizaciones para real-time inference
    """
    
    def __init__(self, num_classes, num_queries=300, hidden_dim=256):
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        
        # ====================== BACKBONE ======================
        # En RT-DETR real: ResNet50/101 + FPN
        # Aquí usamos algo simplificado
        self.backbone = nn.Sequential(
            # Conv1
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            # Bloques residuales simplificados
            self._make_residual_block(64, 128, num_blocks=3),
            self._make_residual_block(128, 256, num_blocks=4),
            self._make_residual_block(256, 512, num_blocks=6),
            self._make_residual_block(512, hidden_dim, num_blocks=3),
        )
        
        # ====================== TRANSFORMER ======================
        # Encoder-Decoder transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=TrainingConfig.NHEADS,
            dim_feedforward=TrainingConfig.DIM_FEEDFORWARD,
            dropout=TrainingConfig.DROPOUT,
            activation='relu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=TrainingConfig.NUM_ENCODER_LAYERS
        )
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=TrainingConfig.NHEADS,
            dim_feedforward=TrainingConfig.DIM_FEEDFORWARD,
            dropout=TrainingConfig.DROPOUT,
            activation='relu',
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=TrainingConfig.NUM_DECODER_LAYERS
        )
        
        # ====================== DETECTION HEADS ======================
        # Query embeddings (learnable)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        
        # Classification head
        self.class_embed = nn.Linear(hidden_dim, num_classes + 1)  # +1 para "no object"
        
        # Bounding box head (cx, cy, w, h)
        self.bbox_embed = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
            nn.Sigmoid()  # Normalizar a [0, 1]
        )
    
    def _make_residual_block(self, in_channels, out_channels, num_blocks):
        """Crear bloque residual simplificado"""
        layers = []
        for i in range(num_blocks):
            if i == 0:
                layers.append(nn.Conv2d(in_channels, out_channels, 3, 
                                       stride=2 if in_channels != out_channels else 1,
                                       padding=1))
            else:
                layers.append(nn.Conv2d(out_channels, out_channels, 3, 
                                       stride=1, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)
    
    def forward(self, images):
        """
        Forward pass
        images: [B, 3, H, W]
        Returns: {
            'pred_logits': [B, num_queries, num_classes+1],
            'pred_boxes': [B, num_queries, 4]
        }
        """
        batch_size = images.size(0)
        
        # 1. Backbone: extraer features
        features = self.backbone(images)  # [B, hidden_dim, H', W']
        
        # 2. Flatten spatial dimensions para transformer
        B, C, H, W = features.shape
        features_flat = features.flatten(2).permute(0, 2, 1)  # [B, H'*W', C]
        
        # 3. Transformer Encoder
        memory = self.transformer_encoder(features_flat)  # [B, H'*W', C]
        
        # 4. Query embeddings
        query_embed = self.query_embed.weight.unsqueeze(0).repeat(batch_size, 1, 1)  # [B, num_queries, C]
        
        # 5. Transformer Decoder
        hs = self.transformer_decoder(query_embed, memory)  # [B, num_queries, C]
        
        # 6. Detection heads
        outputs_class = self.class_embed(hs)  # [B, num_queries, num_classes+1]
        outputs_coord = self.bbox_embed(hs)   # [B, num_queries, 4]
        
        return {
            'pred_logits': outputs_class,
            'pred_boxes': outputs_coord
        }


# ============================================================================
# LOSS FUNCTIONS (HUNGARIAN MATCHING + LOSSES)
# ============================================================================

class DETRLoss(nn.Module):
    """
    Loss de DETR que incluye:
    1. Hungarian matching entre predicciones y ground truth
    2. Classification loss (CrossEntropy)
    3. Bounding box losses (L1 + GIoU)
    """
    
    def __init__(self, num_classes, weight_dict):
        super().__init__()
        self.num_classes = num_classes
        self.weight_dict = weight_dict
        
        # Loss functions
        self.bce_loss = nn.CrossEntropyLoss()
        
    def forward(self, outputs, targets):
        """
        Calcular loss total
        outputs: dict con 'pred_logits' y 'pred_boxes'
        targets: list de dicts con 'boxes' y 'labels'
        """
        pred_logits = outputs['pred_logits']  # [B, num_queries, num_classes+1]
        pred_boxes = outputs['pred_boxes']    # [B, num_queries, 4]
        
        batch_size = pred_logits.size(0)
        
        # Realizar Hungarian matching (simplificado aquí)
        # En implementación real: scipy.optimize.linear_sum_assignment
        indices = self._simple_matching(pred_boxes, pred_logits, targets)
        
        # Calcular losses
        loss_class = self._loss_labels(pred_logits, targets, indices)
        loss_bbox = self._loss_boxes(pred_boxes, targets, indices)
        loss_giou = self._loss_giou(pred_boxes, targets, indices)
        
        # Loss total ponderado
        losses = {
            'loss_class': loss_class,
            'loss_bbox': loss_bbox,
            'loss_giou': loss_giou,
        }
        
        total_loss = sum(losses[k] * self.weight_dict[k] for k in losses.keys())
        losses['loss_total'] = total_loss
        
        return losses
    
    def _simple_matching(self, pred_boxes, pred_logits, targets):
        """
        Matching simplificado (en realidad debería usar Hungarian algorithm)
        Retorna lista de tuplas (pred_idx, gt_idx) para cada batch
        """
        # NOTA: Esta es una simplificación educativa
        # La implementación real usa scipy.optimize.linear_sum_assignment
        # con costos calculados por IoU y classification scores
        
        batch_size = pred_boxes.size(0)
        indices = []
        
        for b in range(batch_size):
            num_gt = len(targets[b]['labels'])
            if num_gt == 0:
                indices.append(([], []))
                continue
            
            # Simplemente tomar las primeras N predicciones
            pred_idx = list(range(num_gt))
            gt_idx = list(range(num_gt))
            indices.append((pred_idx, gt_idx))
        
        return indices
    
    def _loss_labels(self, pred_logits, targets, indices):
        """Classification loss"""
        batch_size = pred_logits.size(0)
        total_loss = 0.0
        
        for b in range(batch_size):
            pred_idx, gt_idx = indices[b]
            if len(gt_idx) == 0:
                continue
            
            src_logits = pred_logits[b, pred_idx]
            target_classes = targets[b]['labels'][gt_idx]
            
            loss = nn.functional.cross_entropy(src_logits, target_classes)
            total_loss += loss
        
        return total_loss / batch_size if batch_size > 0 else torch.tensor(0.0)
    
    def _loss_boxes(self, pred_boxes, targets, indices):
        """L1 loss para bounding boxes"""
        batch_size = pred_boxes.size(0)
        total_loss = 0.0
        
        for b in range(batch_size):
            pred_idx, gt_idx = indices[b]
            if len(gt_idx) == 0:
                continue
            
            src_boxes = pred_boxes[b, pred_idx]
            target_boxes = targets[b]['boxes'][gt_idx]
            
            loss = nn.functional.l1_loss(src_boxes, target_boxes)
            total_loss += loss
        
        return total_loss / batch_size if batch_size > 0 else torch.tensor(0.0)
    
    def _loss_giou(self, pred_boxes, targets, indices):
        """GIoU loss para bounding boxes"""
        # Simplificación: usar L1 en lugar de GIoU real
        return self._loss_boxes(pred_boxes, targets, indices)


# ============================================================================
# TRAINING LOOP
# ============================================================================

class Trainer:
    """Clase para manejar el ciclo de entrenamiento"""
    
    def __init__(self, model, train_loader, val_loader, optimizer, criterion, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.config = config
        self.device = config.DEVICE
        
        # Mover modelo a device
        self.model.to(self.device)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            optimizer, 
            step_size=config.LR_DROP, 
            gamma=0.1
        )
        
        # Tracking
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(self, epoch):
        """Entrenar una época"""
        self.model.train()
        epoch_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.config.NUM_EPOCHS}")
        
        for batch_idx, (images, targets) in enumerate(pbar):
            # Mover a device
            images = images.to(self.device)
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # Calcular loss
            losses = self.criterion(outputs, targets)
            loss = losses['loss_total']
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping (prevenir explosión de gradientes)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.1)
            
            self.optimizer.step()
            
            # Tracking
            epoch_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'loss_cls': f"{losses['loss_class'].item():.4f}",
                'loss_bbox': f"{losses['loss_bbox'].item():.4f}",
            })
        
        avg_loss = epoch_loss / len(self.train_loader)
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    @torch.no_grad()
    def validate(self):
        """Validar el modelo"""
        self.model.eval()
        val_loss = 0.0
        
        for images, targets in tqdm(self.val_loader, desc="Validating"):
            images = images.to(self.device)
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
            
            outputs = self.model(images)
            losses = self.criterion(outputs, targets)
            loss = losses['loss_total']
            
            val_loss += loss.item()
        
        avg_val_loss = val_loss / len(self.val_loader)
        self.val_losses.append(avg_val_loss)
        
        return avg_val_loss
    
    def save_checkpoint(self, epoch, is_best=False):
        """Guardar checkpoint del modelo"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
        }
        
        # Guardar checkpoint regular
        if (epoch + 1) % self.config.SAVE_CHECKPOINT_EVERY == 0:
            path = self.config.CHECKPOINT_DIR / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save(checkpoint, path)
            print(f"💾 Checkpoint guardado: {path}")
        
        # Guardar mejor modelo
        if is_best:
            path = self.config.CHECKPOINT_DIR / "best_model.pth"
            torch.save(checkpoint, path)
            print(f"⭐ Mejor modelo guardado: {path}")
    
    def train(self):
        """Loop principal de entrenamiento"""
        print("\n" + "="*80)
        print("🚀 INICIANDO ENTRENAMIENTO RT-DETR")
        print("="*80)
        print(f"Device: {self.device}")
        print(f"Batch size: {self.config.BATCH_SIZE}")
        print(f"Learning rate: {self.config.LEARNING_RATE}")
        print(f"Epochs: {self.config.NUM_EPOCHS}")
        print(f"Clases: {self.config.NUM_CLASSES}")
        print("="*80 + "\n")
        
        for epoch in range(self.config.NUM_EPOCHS):
            # Entrenar
            train_loss = self.train_epoch(epoch)
            
            # Validar
            val_loss = self.validate()
            
            # Scheduler step
            self.scheduler.step()
            
            # Logging
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"\n📊 Epoch {epoch+1}/{self.config.NUM_EPOCHS}")
            print(f"   Train Loss: {train_loss:.4f}")
            print(f"   Val Loss:   {val_loss:.4f}")
            print(f"   LR:         {current_lr:.6f}")
            
            # Guardar checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1
            
            self.save_checkpoint(epoch, is_best=is_best)
            
            # Early stopping
            if self.epochs_without_improvement >= self.config.EARLY_STOPPING_PATIENCE:
                print(f"\n⚠️  Early stopping después de {epoch+1} epochs")
                print(f"    Sin mejora durante {self.config.EARLY_STOPPING_PATIENCE} epochs")
                break
        
        print("\n" + "="*80)
        print("✅ ENTRENAMIENTO COMPLETADO")
        print(f"   Mejor Val Loss: {self.best_val_loss:.4f}")
        print("="*80 + "\n")


# ============================================================================
# EXPORTACIÓN A ONNX
# ============================================================================

def export_to_onnx(model, output_path="model.onnx"):
    """
    Exportar modelo PyTorch a formato ONNX para inferencia
    """
    print("\n" + "="*80)
    print("📦 EXPORTANDO MODELO A ONNX")
    print("="*80)
    
    model.eval()
    model.cpu()
    
    # Crear input dummy
    dummy_input = torch.randn(1, 3, 
                             TrainingConfig.INPUT_SIZE[0], 
                             TrainingConfig.INPUT_SIZE[1])
    
    # Exportar
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['images'],
        output_names=['pred_logits', 'pred_boxes'],
        dynamic_axes={
            'images': {0: 'batch_size'},
            'pred_logits': {0: 'batch_size'},
            'pred_boxes': {0: 'batch_size'}
        }
    )
    
    print(f"✅ Modelo exportado: {output_path}")
    print(f"   Input shape: (batch, 3, {TrainingConfig.INPUT_SIZE[0]}, {TrainingConfig.INPUT_SIZE[1]})")
    print(f"   Outputs:")
    print(f"     - pred_logits: (batch, {TrainingConfig.NUM_QUERIES}, {TrainingConfig.NUM_CLASSES + 1})")
    print(f"     - pred_boxes: (batch, {TrainingConfig.NUM_QUERIES}, 4)")
    print("="*80 + "\n")


# ============================================================================
# MAIN - EJECUTAR ENTRENAMIENTO
# ============================================================================

def main():
    """Función principal para ejecutar el entrenamiento"""
    
    print("\n" + "="*80)
    print("           ENTRENAMIENTO RT-DETR - DETECCIÓN VEHICULAR")
    print("="*80)
    print()
    print("⚠️  NOTA IMPORTANTE:")
    print("    Este script es EDUCATIVO y muestra cómo se habría entrenado")
    print("    un modelo RT-DETR para detección de vehículos.")
    print()
    print("    Para ejecutarlo realmente necesitas:")
    print("    1. Dataset de imágenes de tráfico anotadas (miles de imágenes)")
    print("    2. GPU con CUDA (preferiblemente 8GB+ VRAM)")
    print("    3. PyTorch instalado con soporte CUDA")
    print("    4. Varios días de entrenamiento")
    print()
    print("="*80 + "\n")
    
    # Crear directorios
    TrainingConfig.create_dirs()
    
    # ========== PREPARAR DATOS ==========
    print("📁 Preparando datasets...")
    
    # Transforms
    train_transform = get_transforms(augment=True)
    val_transform = get_transforms(augment=False)
    
    # Datasets (ESTO FALLARÍA sin datos reales)
    try:
        train_dataset = VehicleDetectionDataset(
            TrainingConfig.TRAIN_IMAGES,
            TrainingConfig.TRAIN_LABELS,
            transform=train_transform,
            augment=True
        )
        
        val_dataset = VehicleDetectionDataset(
            TrainingConfig.VAL_IMAGES,
            TrainingConfig.VAL_LABELS,
            transform=val_transform,
            augment=False
        )
    except Exception as e:
        print(f"\n❌ Error al cargar dataset: {e}")
        print("\n💡 Para usar este script necesitas:")
        print(f"   - Crear: {TrainingConfig.TRAIN_IMAGES}")
        print(f"   - Crear: {TrainingConfig.TRAIN_LABELS}")
        print(f"   - Crear: {TrainingConfig.VAL_IMAGES}")
        print(f"   - Crear: {TrainingConfig.VAL_LABELS}")
        print("\n   Con imágenes y anotaciones en formato YOLO.")
        print("\n   Ejemplo de anotación (.txt):")
        print("   0 0.5 0.5 0.2 0.3")
        print("   ^class ^cx ^cy ^w ^h (normalizados 0-1)\n")
        return
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=TrainingConfig.BATCH_SIZE,
        shuffle=True,
        num_workers=TrainingConfig.NUM_WORKERS,
        collate_fn=lambda x: tuple(zip(*x))  # Custom collate
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=TrainingConfig.BATCH_SIZE,
        shuffle=False,
        num_workers=TrainingConfig.NUM_WORKERS,
        collate_fn=lambda x: tuple(zip(*x))
    )
    
    print(f"✅ Train set: {len(train_dataset)} imágenes")
    print(f"✅ Val set: {len(val_dataset)} imágenes")
    
    # ========== CREAR MODELO ==========
    print("\n🏗️  Creando modelo RT-DETR...")
    model = SimplifiedRTDETR(
        num_classes=TrainingConfig.NUM_CLASSES,
        num_queries=TrainingConfig.NUM_QUERIES,
        hidden_dim=TrainingConfig.HIDDEN_DIM
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ Modelo creado")
    print(f"   Total parámetros: {total_params:,}")
    print(f"   Parámetros entrenables: {trainable_params:,}")
    
    # ========== LOSS Y OPTIMIZER ==========
    weight_dict = {
        'loss_class': TrainingConfig.WEIGHT_LOSS_CLASS,
        'loss_bbox': TrainingConfig.WEIGHT_LOSS_BBOX,
        'loss_giou': TrainingConfig.WEIGHT_LOSS_GIOU,
    }
    
    criterion = DETRLoss(
        num_classes=TrainingConfig.NUM_CLASSES,
        weight_dict=weight_dict
    )
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=TrainingConfig.LEARNING_RATE,
        weight_decay=TrainingConfig.WEIGHT_DECAY
    )
    
    # ========== ENTRENAR ==========
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        config=TrainingConfig
    )
    
    trainer.train()
    
    # ========== EXPORTAR A ONNX ==========
    best_model_path = TrainingConfig.CHECKPOINT_DIR / "best_model.pth"
    if best_model_path.exists():
        print("\n📦 Cargando mejor modelo para exportación...")
        checkpoint = torch.load(best_model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        export_to_onnx(
            model,
            output_path=str(TrainingConfig.OUTPUT_DIR / "rt_detr_vehicle.onnx")
        )
    
    print("\n✅ Proceso completado!")
    print(f"   Checkpoints guardados en: {TrainingConfig.CHECKPOINT_DIR}")
    print(f"   Logs guardados en: {TrainingConfig.LOGS_DIR}")


# ============================================================================
# INFORMACIÓN ADICIONAL SOBRE EL PROCESO
# ============================================================================

def print_training_info():
    """
    Imprimir información detallada sobre el proceso de entrenamiento
    """
    info = """
    
===============================================================================
                    INFORMACIÓN DEL PROCESO DE ENTRENAMIENTO
===============================================================================

1. PREPARACIÓN DEL DATASET
   -------------------------
   Antes de entrenar necesitas:
   
   a) Recolectar imágenes de tráfico vehicular
      - Miles de imágenes de diferentes condiciones
      - Diversos ángulos de cámara
      - Diferentes condiciones de iluminación
      - Variedad de vehículos
   
   b) Anotar las imágenes
      - Herramientas: LabelImg, CVAT, Roboflow, Label Studio
      - Formato YOLO: <class> <x_center> <y_center> <width> <height>
      - Todas las coordenadas normalizadas (0-1)
   
   c) Dividir en train/val/test
      - Train: 70-80% de los datos
      - Validation: 10-15% de los datos
      - Test: 10-15% de los datos

2. ESTRUCTURA DEL DATASET ESPERADA
   --------------------------------
   dataset/
   ├── images/
   │   ├── train/
   │   │   ├── img001.jpg
   │   │   ├── img002.jpg
   │   │   └── ...
   │   └── val/
   │       ├── val001.jpg
   │       └── ...
   └── labels/
       ├── train/
       │   ├── img001.txt
       │   ├── img002.txt
       │   └── ...
       └── val/
           ├── val001.txt
           └── ...

3. FORMATO DE ANOTACIONES (.txt)
   ------------------------------
   Cada archivo .txt contiene una línea por objeto:
   
   <class_id> <x_center> <y_center> <width> <height>
   
   Ejemplo (img001.txt):
   0 0.5167 0.4583 0.2083 0.1667
   0 0.3500 0.6000 0.1500 0.1200
   2 0.7000 0.5500 0.1800 0.2000
   
   Donde:
   - class_id: 0=Auto, 1=Autobus, 2=Camioneta, 3=Moto
   - Todas las coordenadas están normalizadas (0-1)

4. REQUISITOS DE HARDWARE
   -----------------------
   Mínimo recomendado:
   - GPU: NVIDIA con 8GB+ VRAM (RTX 3070, RTX 4060, etc.)
   - RAM: 16GB+
   - Storage: 50GB+ libre (dataset + checkpoints)
   - CPU: 6+ cores
   
   Óptimo:
   - GPU: NVIDIA con 24GB+ VRAM (RTX 4090, A100)
   - RAM: 32GB+
   - Storage: 100GB+ SSD
   - CPU: 8+ cores

5. TIEMPO DE ENTRENAMIENTO ESTIMADO
   ---------------------------------
   Con dataset de ~10,000 imágenes:
   - GPU RTX 3070: ~3-5 días
   - GPU RTX 4090: ~1-2 días
   - GPU A100: ~12-24 horas
   
   Para 100 epochs con batch size 8.

6. DEPENDENCIAS NECESARIAS
   ------------------------
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   pip install numpy opencv-python pillow tqdm pyyaml
   pip install scipy  # Para Hungarian matching
   pip install tensorboard  # Para logging (opcional)

7. AJUSTES DE HIPERPARÁMETROS
   ---------------------------
   Si el modelo no converge:
   - Reducir learning rate (1e-5)
   - Aumentar batch size (requiere más VRAM)
   - Usar más data augmentation
   - Aumentar weight_decay
   
   Si hay overfitting:
   - Más data augmentation
   - Más dropout
   - Early stopping más agresivo
   - Regularización L2 mayor

8. MONITOREO DURANTE ENTRENAMIENTO
   --------------------------------
   Observa estos valores:
   - loss_total debe disminuir constantemente
   - loss_class convergente a ~0.5-1.0
   - loss_bbox convergente a ~0.1-0.3
   - Val loss no debe crecer (overfitting)

9. DESPUÉS DEL ENTRENAMIENTO
   --------------------------
   a) Exportar a ONNX (se hace automáticamente)
   b) Optimizar con ONNX Simplifier:
      python -m onnxsim model.onnx model.sim.onnx
   c) Validar en dataset de test
   d) Probar en videos reales
   e) Fine-tuning si es necesario

10. ALTERNATIVAS PRÁCTICAS
    ----------------------
    Si no tienes recursos para entrenar:
    
    a) Usar modelos pre-entrenados:
       - YOLOv8 de Ultralytics
       - RT-DETR oficial de Baidu
       - YOLO-NAS de Deci AI
    
    b) Fine-tuning:
       - Partir de modelo pre-entrenado en COCO
       - Entrenar solo últimas capas
       - Requiere menos datos y tiempo
    
    c) Servicios cloud:
       - Google Colab (GPU gratis limitado)
       - Roboflow Train (automático)
       - AWS/Azure/GCP (pago por uso)

===============================================================================
"""
    print(info)


if __name__ == "__main__":
    # Imprimir información detallada
    print_training_info()
    
    # Ejecutar entrenamiento (fallará sin dataset)
    # main()
    
    print("\n💡 Para ejecutar el entrenamiento, descomenta la línea 'main()' arriba")
    print("   y asegúrate de tener el dataset preparado.\n")
