"""
Object Detection System — Enhanced Training
Project  : Object Detection System
File     : train.py
Run      : python train.py
"""

from ultralytics import YOLO
import argparse

def train(model_size="n", epochs=50, dataset="coco128.yaml"):
    print("=" * 60)
    print("  Object Detection System — Training")
    print(f"  Dataset : {dataset}  |  Model : YOLOv8{model_size}")
    print("=" * 60)

    model = YOLO(f"yolov8{model_size}.pt")

    results = model.train(
        data        = dataset,
        epochs      = epochs,
        imgsz       = 640,
        batch       = 16,
        project     = "runs/detect",
        name        = f"training_{model_size}",
        exist_ok    = True,
        pretrained  = True,
        plots       = True,
        verbose     = True,
        # Enhanced settings for better accuracy
        augment     = True,       # Data augmentation
        mosaic      = 1.0,        # Mosaic augmentation
        mixup       = 0.1,        # MixUp augmentation
        copy_paste  = 0.1,        # Copy-Paste augmentation
        degrees     = 10.0,       # Rotation
        translate   = 0.1,        # Translation
        scale       = 0.5,        # Scale
        fliplr      = 0.5,        # Horizontal flip
        hsv_h       = 0.015,      # Hue augmentation
        hsv_s       = 0.7,        # Saturation augmentation
        hsv_v       = 0.4,        # Value augmentation
        patience    = 20,         # Early stopping patience
        optimizer   = "AdamW",    # Better optimizer
        lr0         = 0.001,      # Initial learning rate
        lrf         = 0.01,       # Final lr = lr0 * lrf
        weight_decay= 0.0005,
        warmup_epochs = 3,
        cos_lr      = True,       # Cosine LR scheduler
        save_period = 10,         # Save checkpoint every 10 epochs
        workers     = 4,
    )

    best_weights = f"runs/detect/training_{model_size}/weights/best.pt"
    print(f"\n✅ Training Complete!")
    print(f"   Best weights: {best_weights}")
    print(f"   Use this path in app.py sidebar\n")
    return best_weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size",    default="n",
                        choices=["n","s","m","l","x"],
                        help="Model size: n=nano, s=small, m=medium, l=large, x=xlarge")
    parser.add_argument("--epochs",  type=int, default=50)
    parser.add_argument("--dataset", default="coco128.yaml",
                        help="Dataset yaml (coco128.yaml, coco.yaml, or custom)")
    args = parser.parse_args()

    train(model_size=args.size, epochs=args.epochs, dataset=args.dataset)
