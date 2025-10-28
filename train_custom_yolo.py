#!/usr/bin/env python3
"""
Simplified YOLOv8 Training Script for Question Paper Detection
"""

import torch
from ultralytics import YOLO
from pathlib import Path
import yaml
import cv2
import numpy as np


def quick_setup_and_train():
    """Quick setup and training for your question paper images."""
    
    print("🚀 Quick YOLOv8 Training Setup")
    print("=" * 50)
    
    # Step 1: Create minimal dataset structure
    dataset_dir = Path("yolo_dataset")
    
    # Create directories
    dirs = [
        dataset_dir / "images" / "train",
        dataset_dir / "labels" / "train"
    ]
    
    for dir_path in dirs:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Step 2: Create dataset config
    config = {
        'path': str(dataset_dir.absolute()),
        'train': 'images/train',
        'val': 'images/train',  # Use same for validation (small dataset)
        'nc': 3,  # 3 classes for simplicity
        'names': ['question_area', 'answer_area', 'text_region']
    }
    
    config_path = dataset_dir / "data.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    
    print(f"✅ Dataset config created: {config_path}")
    
    # Step 3: Copy and create basic annotations for your images
    from exam_correction_pipeline import ExamCorrectionPipeline
    
    pipeline = ExamCorrectionPipeline()
    
    # Process your images
    for i, img_name in enumerate(["1.jpg", "2.jpg"]):
        if Path(img_name).exists():
            # Copy image
            dest_img = dataset_dir / "images" / "train" / f"paper_{i+1}.jpg"
            import shutil
            shutil.copy2(img_name, dest_img)
            
            # Create basic annotations
            create_basic_annotations(str(dest_img), pipeline)
            print(f"✅ Processed: {img_name}")
    
    # Step 4: Train model
    print("\n🏋️ Starting Training...")
    
    model = YOLO('yolov8n.pt')  # Load pretrained model
    
    # Train with minimal settings
    results = model.train(
        data=str(config_path),
        epochs=20,  # Small number for quick training
        imgsz=640,
        batch=1,    # Small batch for limited data
        name='question_paper_model',
        project='runs/detect',
        patience=10,
        save=True,
        plots=True,
        device='cpu'  # Use CPU for compatibility
    )
    
    print("🎉 Training completed!")
    print(f"📁 Model saved at: runs/detect/question_paper_model/weights/best.pt")
    
    return "runs/detect/question_paper_model/weights/best.pt"


def create_basic_annotations(img_path, pipeline):
    """Create basic YOLO annotations from detected regions."""
    
    # Detect regions
    detected_regions = pipeline.detect_layout(img_path, "temp_output")
    
    # Load image for dimensions
    image = cv2.imread(img_path)
    h, w = image.shape[:2]
    
    # Convert to YOLO format
    annotations = []
    
    for region in detected_regions[:10]:  # Limit to 10 regions
        bbox = region['bbox']
        x1, y1, x2, y2 = bbox
        
        # Convert to normalized YOLO format
        center_x = (x1 + x2) / 2 / w
        center_y = (y1 + y2) / 2 / h
        width = (x2 - x1) / w
        height = (y2 - y1) / h
        
        # Simple classification (you can improve this)
        if width > 0.5:  # Wide regions are likely question areas
            class_id = 0  # question_area
        elif height > 0.1:  # Tall regions might be answer areas
            class_id = 1  # answer_area
        else:
            class_id = 2  # text_region
        
        annotations.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")
    
    # Save annotations
    dataset_root = Path(img_path).parent.parent.parent  # Go up to yolo_dataset
    label_path = dataset_root / "labels" / "train" / f"{Path(img_path).stem}.txt"
    with open(label_path, 'w') as f:
        f.write('\n'.join(annotations))
    
    # Cleanup temp directory
    import shutil
    if Path("temp_output").exists():
        shutil.rmtree("temp_output")


def test_trained_model(model_path, test_image):
    """Test the trained model on an image."""
    
    print(f"\n🧪 Testing model on: {test_image}")
    
    if not Path(model_path).exists():
        print(f"❌ Model not found: {model_path}")
        return
    
    # Load trained model
    model = YOLO(model_path)
    
    # Run inference
    results = model(test_image, conf=0.3)  # Lower confidence threshold
    
    # Save results
    for i, result in enumerate(results):
        output_path = f"custom_yolo_result_{Path(test_image).stem}.jpg"
        result.save(output_path)
        print(f"✅ Result saved: {output_path}")
        
        # Print detection info
        boxes = result.boxes
        if boxes is not None:
            print(f"📊 Detected {len(boxes)} regions:")
            for j, box in enumerate(boxes):
                conf = box.conf[0].item()
                cls = int(box.cls[0].item())
                class_names = ['question_area', 'answer_area', 'text_region']
                print(f"   {j+1}. {class_names[cls]} (confidence: {conf:.3f})")
        else:
            print("❌ No regions detected")
    
    return results


def update_pipeline_with_custom_model(model_path):
    """Update the main pipeline to use your custom trained model."""
    
    if not Path(model_path).exists():
        print(f"❌ Model not found: {model_path}")
        return
    
    # Create updated pipeline script
    updated_script = f'''
# Updated pipeline initialization with your custom model
from exam_correction_pipeline import ExamCorrectionPipeline

# Initialize with your custom YOLO model
pipeline = ExamCorrectionPipeline(yolo_model_path="{model_path}")

# Test on your images
results_1 = pipeline.run_pipeline("1.jpg", "model_answers_1.json", "custom_results_1")
results_2 = pipeline.run_pipeline("2.jpg", "model_answers_2.json", "custom_results_2")

print("✅ Pipeline updated with custom model!")
'''
    
    with open("use_custom_model.py", "w", encoding='utf-8') as f:
        f.write(updated_script)
    
    print("✅ Created use_custom_model.py - run this to use your trained model")


if __name__ == "__main__":
    print("🎯 YOLOv8 Custom Training for Question Papers")
    print("=" * 60)
    
    # Quick training
    model_path = quick_setup_and_train()
    
    # Test the model
    if Path("1.jpg").exists():
        test_trained_model(model_path, "1.jpg")
    
    if Path("2.jpg").exists():
        test_trained_model(model_path, "2.jpg")
    
    # Create script to use custom model
    update_pipeline_with_custom_model(model_path)
    
    print("\n" + "=" * 60)
    print("🎉 CUSTOM YOLO TRAINING COMPLETED!")
    print("=" * 60)
    print("\n📋 What was created:")
    print("   📁 yolo_dataset/ - Training dataset")
    print("   🤖 runs/detect/question_paper_model/ - Trained model")
    print("   🖼️  custom_yolo_result_*.jpg - Test results")
    print("   📜 use_custom_model.py - Script to use your model")
    
    print("\n🚀 Next Steps:")
    print("   1. Review the test results images")
    print("   2. If results look good, run: python use_custom_model.py")
    print("   3. For better results, add more images and retrain")
    
    print("\n💡 To improve the model:")
    print("   1. Add more question paper images to yolo_dataset/images/train/")
    print("   2. Create better annotations using LabelImg")
    print("   3. Increase epochs in training (change epochs=20 to epochs=100)")
    print("   4. Use larger model (yolov8s.pt or yolov8m.pt instead of yolov8n.pt)")