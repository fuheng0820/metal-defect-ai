# GC10-DET YOLOv8 Baseline Summary

Run date: 2026-06-29

Environment:
- Model: YOLOv8n
- Epochs: 50
- Image size: 640
- Device: NVIDIA GeForce RTX 2060
- PyTorch: 2.5.1+cu121
- Dataset: GC10-DET converted to YOLO format

Final validation printed by `train_yolo_gc10.py` after loading `best.pt`:
- mAP@0.5: 0.6966
- mAP@0.5:0.95: 0.353
- Precision: 0.6741
- Recall: 0.6608

Best epoch in `results.csv` by mAP@0.5:0.95:
- Epoch: 48
- mAP@0.5: 0.693850
- mAP@0.5:0.95: 0.353380
- Precision: 0.681120
- Recall: 0.657800

Key artifacts:
- Best checkpoint: `results/gc10_yolo_baseline/train/weights/best.pt`
- Last checkpoint: `results/gc10_yolo_baseline/train/weights/last.pt`
- Training metrics CSV: `results/gc10_yolo_baseline/train/results.csv`
- Training curves: `results/gc10_yolo_baseline/train/results.png`
- PR curve: `results/gc10_yolo_baseline/train/BoxPR_curve.png`
- Confusion matrix: `results/gc10_yolo_baseline/train/confusion_matrix.png`
- Prediction samples: `results/gc10_yolo_baseline/predictions/`

Prediction output:
- Saved prediction images: 20
- Prediction command: `python src/detection/predict_yolo_gc10.py`
