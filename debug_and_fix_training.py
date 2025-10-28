#!/usr/bin/env python3
"""
Debug green box extraction and fix training issues
"""

import cv2
import numpy as np
import os
from pathlib import Path
import shutil
from ultralytics import YOLO
import yaml


def debug_green_extraction(image_path: str, marked_path: str):
    """Debug why green boxes aren't being extracted properly."""
    
    print(f"\n🔍 DEBUGGING: {image_path} -> {marked_path}")
    print("=" * 50)
    
    # Load images
    original = cv2.imread(image_path)
    marked = cv2.imread(marked_path)
    
    if original is None or marked is None:
        print("❌ Could not load images")
        return []
    
    print(f"Original size: {original.shape}")
    print(f"Marked size: {marked.shape}")
    
    # Convert marked image to HSV
    hsv = cv2.cvtColor(marked, cv2.COLOR_BGR2HSV)
    
    # Try multiple green detection strategies
    strategies = [
        ("Standard Green", np.array([40, 40, 40]), np.array([80, 255, 255])),
        ("Wide Green", np.array([35, 30, 30]), np.array([85, 255, 255])),
        ("Bright Green", np.array([50, 100, 100]), np.array([70, 255, 255])),
        ("All Green", np.array([30, 20, 20]), np.array([90, 255, 255])),
    ]
    
    all_boxes = []
    
    for strategy_name, lower, upper in strategies:
        print(f"\n🎯 Strategy: {strategy_name}")
        
        # Create mask
        mask = cv2.inRange(hsv, lower, upper)
        green_pixels = cv2.countNonZero(mask)
        print(f"   Green pixels: {green_pixels}")
        
        if green_pixels > 0:
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            print(f"   Contours found: {len(contours)}")
            
            boxes = []
            for i, contour in enumerate(contours):
                x, y, w, h = cv2.boundingRect(contour)
                area = w * h
                contour_area = cv2.contourArea(contour)
                fill_ratio = contour_area / area if area > 0 else 0
                
                # Very lenient filtering
                if area > 200 and w > 20 and h > 10:
                    boxes.append((x, y, w, h))
                    print(f"     Box {i}: ({x},{y},{w},{h}) area={area} fill={fill_ratio:.2f}")
            
            if len(boxes) > len(all_boxes):
                all_boxes = boxes
                print(f"   ✅ Best strategy so far: {len(boxes)} boxes")
        
        # Save debug mask
        cv2.imwrite(f"debug_mask_{Path(marked_path).stem}_{strategy_name.replace(' ', '_')}.jpg", mask)
    
    # Create visualization of best boxes
    if all_boxes:
        vis_img = original.copy()
        for i, (x, y, w, h) in enumerate(all_boxes):
            cv2.rectangle(vis_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(vis_img, f'Q{i+1}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imwrite(f"debug_boxes_{Path(image_path).stem}.jpg", vis_img)
        print(f"\n✅ Visualization saved: debug_boxes_{Path(image_path).stem}.jpg")
    
    return all_boxes


def create_comprehensive_dataset():
    """Create dataset with manual box extraction if needed."""
    
    print("\n📦 CREATING COMPREHENSIVE DATASET")
    print("=" * 50)
    
    # Debug both images
    boxes_1 = debug_green_extraction("1.jpg", "1_marked.jpg")
    boxes_2 = debug_green_extraction("2.jpg", "2_marked.jpg")
    
    # If no boxes found in 1.jpg, let's manually define some based on typical question layout
    if len(boxes_1) == 0:
        print("\n🔧 No boxes found in 1_marked.jpg, using manual fallback")
        
        # Load image to get dimensions
        img1 = cv2.imread("1.jpg")
        h1, w1 = img1.shape[:2]
        
        # Define typical question regions (you may need to adjust these)
        # These are rough estimates - you should adjust based on your actual image
        manual_boxes_1 = [
            (50, 100, 400, 80),   # Question 1
            (50, 200, 400, 80),   # Question 2  
            (50, 300, 400, 80),   # Question 3
            (50, 400, 400, 80),   # Question 4
        ]
        
        # Filter boxes that are within image bounds
        boxes_1 = [(x, y, w, h) for x, y, w, h in manual_boxes_1 
                   if x >= 0 and y >= 0 and x + w <= w1 and y + h <= h1]
        
        print(f"   Using {len(boxes_1)} manual boxes for 1.jpg")
        
        # Create visualization
        vis_img = img1.copy()
        for i, (x, y, w, h) in enumerate(boxes_1):
            cv2.rectangle(vis_img, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(vis_img, f'M{i+1}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        cv2.imwrite("manual_boxes_1.jpg", vis_img)
        print(f"   Manual boxes visualization: manual_boxes_1.jpg")
    
    # Create dataset directory
    dataset_dir = Path("datasets/comprehensive_question_detection")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    (dataset_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    
    total_annotations = 0
    
    # Process both images
    for img_file, boxes in [("1.jpg", boxes_1), ("2.jpg", boxes_2)]:
        if len(boxes) == 0:
            print(f"⚠️  Skipping {img_file} - no boxes")
            continue
        
        print(f"\n📸 Processing {img_file} with {len(boxes)} boxes")
        
        # Copy image
        img_name = f"{Path(img_file).stem}.jpg"
        shutil.copy2(img_file, dataset_dir / "images" / "train" / img_name)
        
        # Get image dimensions
        img = cv2.imread(img_file)
        img_h, img_w = img.shape[:2]
        
        # Convert to YOLO format
        yolo_annotations = []
        for x, y, w, h in boxes:
            center_x = (x + w / 2) / img_w
            center_y = (y + h / 2) / img_h
            norm_width = w / img_w
            norm_height = h / img_h
            
            yolo_line = f"0 {center_x:.6f} {center_y:.6f} {norm_width:.6f} {norm_height:.6f}"
            yolo_annotations.append(yolo_line)
        
        # Save annotations
        label_file = dataset_dir / "labels" / "train" / f"{Path(img_file).stem}.txt"
        with open(label_file, 'w') as f:
            f.write('\n'.join(yolo_annotations))
        
        total_annotations += len(boxes)
        print(f"   ✅ Saved {len(boxes)} annotations")
    
    # Create data.yaml
    data_yaml = {
        'path': str(dataset_dir.absolute()),
        'train': 'images/train',
        'val': 'images/train',
        'nc': 1,
        'names': ['question_region']
    }
    
    with open(dataset_dir / "data.yaml", 'w') as f:
        yaml.dump(data_yaml, f)
    
    print(f"\n🎯 Comprehensive Dataset Complete!")
    print(f"   Total annotations: {total_annotations}")
    print(f"   Dataset location: {dataset_dir}")
    
    return dataset_dir


def train_comprehensive_model(dataset_dir):
    """Train model with comprehensive dataset."""
    
    print(f"\n🏋️ TRAINING COMPREHENSIVE MODEL")
    print("=" * 50)
    
    try:
        model = YOLO("yolov8n.pt")
        
        results = model.train(
            data=str(dataset_dir / "data.yaml"),
            epochs=80,
            imgsz=640,
            batch=1,  # Very small batch
            name="comprehensive_question_detector",
            patience=25,
            save_period=20,
            lr0=0.001,  # Lower learning rate
            warmup_epochs=5
        )
        
        model_path = Path("runs/detect/comprehensive_question_detector/weights/best.pt")
        print(f"\n🎉 Training completed!")
        print(f"📁 Model saved: {model_path}")
        
        return str(model_path)
        
    except Exception as e:
        print(f"❌ Training error: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_comprehensive_model(model_path):
    """Test with very low confidence thresholds."""
    
    print(f"\n🧪 TESTING WITH LOW CONFIDENCE")
    print("=" * 50)
    
    if not model_path or not Path(model_path).exists():
        print("❌ No model to test")
        return
    
    model = YOLO(model_path)
    
    # Test with multiple confidence levels
    confidence_levels = [0.01, 0.05, 0.1, 0.2, 0.3]
    
    for img_path in ["1.jpg", "2.jpg"]:
        if not Path(img_path).exists():
            continue
            
        print(f"\n📸 Testing {img_path}:")
        
        for conf in confidence_levels:
            results = model(img_path, conf=conf, iou=0.3)
            
            if len(results) > 0 and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                print(f"   conf={conf}: {len(boxes)} detections")
                
                # Save result for best confidence
                if conf == 0.01:
                    result_img = results[0].plot()
                    output_path = f"comprehensive_result_{Path(img_path).stem}_conf{conf}.jpg"
                    cv2.imwrite(output_path, result_img)
                    print(f"     💾 Saved: {output_path}")
            else:
                print(f"   conf={conf}: no detections")


def main():
    """Main debugging and training function."""
    
    print("🔧 DEBUG AND FIX TRAINING")
    print("=" * 60)
    
    # Step 1: Debug and create comprehensive dataset
    dataset_dir = create_comprehensive_dataset()
    
    # Step 2: Train comprehensive model
    model_path = train_comprehensive_model(dataset_dir)
    
    # Step 3: Test with low confidence
    test_comprehensive_model(model_path)
    
    print(f"\n" + "=" * 60)
    print(f"🎉 DEBUG AND TRAINING COMPLETED!")
    print("=" * 60)
    
    if model_path:
        print(f"\n✅ SUCCESS:")
        print(f"   🔍 Debug visualizations created")
        print(f"   📦 Comprehensive dataset with manual fallbacks")
        print(f"   🤖 Model trained: {model_path}")
        print(f"   🧪 Low confidence testing completed")
        
        print(f"\n📋 FILES CREATED:")
        print(f"   - debug_mask_*.jpg (color detection masks)")
        print(f"   - debug_boxes_*.jpg (extracted boxes)")
        print(f"   - manual_boxes_*.jpg (manual fallback boxes)")
        print(f"   - comprehensive_result_*.jpg (detection results)")


if __name__ == "__main__":
    main()