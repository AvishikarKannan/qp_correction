#!/usr/bin/env python3
"""
Fix green box extraction and retrain YOLO model
"""

import cv2
import numpy as np
import os
from pathlib import Path
import shutil
from ultralytics import YOLO
import yaml


def extract_green_boxes_robust(image_path: str):
    """More robust green box extraction."""
    
    print(f"🔍 Extracting green boxes from: {image_path}")
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    h, w = image.shape[:2]
    print(f"  Image size: {w}x{h}")
    
    # Convert to HSV for better color detection
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Multiple green color ranges to catch different shades
    green_ranges = [
        (np.array([40, 40, 40]), np.array([80, 255, 255])),    # Standard green
        (np.array([35, 50, 50]), np.array([85, 255, 255])),    # Wider green
        (np.array([45, 30, 30]), np.array([75, 255, 255])),    # Lighter green
    ]
    
    # Create combined mask for all green ranges
    green_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    
    for lower_green, upper_green in green_ranges:
        mask = cv2.inRange(hsv, lower_green, upper_green)
        green_mask = cv2.bitwise_or(green_mask, mask)
    
    # Morphological operations to clean up the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
    
    # Find contours of green regions
    contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Extract bounding boxes with more flexible criteria
    boxes = []
    for i, contour in enumerate(contours):
        # Get bounding rectangle
        x, y, width, height = cv2.boundingRect(contour)
        
        # Check if box is within image bounds
        if x < 0 or y < 0 or x + width > w or y + height > h:
            print(f"    Skipping out-of-bounds box: ({x}, {y}, {width}, {height})")
            continue
        
        # Filter by size (should be reasonably sized boxes)
        area = width * height
        if area > 500 and width > 30 and height > 15:  # More lenient size requirements
            
            # Check aspect ratio (should be somewhat rectangular)
            aspect_ratio = width / height
            if 0.2 <= aspect_ratio <= 20:  # Very wide range for different question types
                
                # Check contour area vs bounding box area
                contour_area = cv2.contourArea(contour)
                rect_area = width * height
                fill_ratio = contour_area / rect_area
                
                # Accept both filled and hollow rectangles
                if 0.1 <= fill_ratio <= 1.0:  # Much more flexible
                    boxes.append((x, y, width, height))
                    print(f"    Found box: ({x}, {y}, {width}, {height}) - Area: {area}, Fill: {fill_ratio:.2f}")
                else:
                    print(f"    Rejected box (fill ratio {fill_ratio:.2f}): ({x}, {y}, {width}, {height})")
            else:
                print(f"    Rejected box (aspect ratio {aspect_ratio:.2f}): ({x}, {y}, {width}, {height})")
        else:
            print(f"    Rejected box (too small {area}): ({x}, {y}, {width}, {height})")
    
    print(f"  ✅ Extracted {len(boxes)} green boxes")
    return boxes


def create_yolo_dataset_fixed():
    """Create YOLO dataset with fixed extraction."""
    
    print("📦 Creating Fixed YOLO Dataset")
    print("=" * 40)
    
    # Create dataset directory
    dataset_dir = Path("datasets/fixed_question_detection")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    (dataset_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    
    # Process images
    image_mappings = {
        "1.jpg": "1_marked.jpg",
        "2.jpg": "2_marked.jpg"
    }
    
    total_annotations = 0
    
    for original_img, marked_img in image_mappings.items():
        print(f"\n📸 Processing: {original_img}")
        
        if not Path(original_img).exists():
            print(f"  ❌ Original image not found: {original_img}")
            continue
            
        if not Path(marked_img).exists():
            print(f"  ❌ Marked image not found: {marked_img}")
            continue
        
        # Extract green boxes
        boxes = extract_green_boxes_robust(marked_img)
        
        if len(boxes) == 0:
            print(f"  ⚠️  No boxes found in {marked_img}")
            continue
        
        # Copy original image to dataset
        img_name = f"{Path(original_img).stem}.jpg"
        shutil.copy2(original_img, dataset_dir / "images" / "train" / img_name)
        
        # Get image dimensions
        img = cv2.imread(original_img)
        img_h, img_w = img.shape[:2]
        
        # Convert boxes to YOLO format
        yolo_annotations = []
        for x, y, w, h in boxes:
            # Convert to YOLO format (normalized center_x, center_y, width, height)
            center_x = (x + w / 2) / img_w
            center_y = (y + h / 2) / img_h
            norm_width = w / img_w
            norm_height = h / img_h
            
            # YOLO format: class_id center_x center_y width height
            yolo_line = f"0 {center_x:.6f} {center_y:.6f} {norm_width:.6f} {norm_height:.6f}"
            yolo_annotations.append(yolo_line)
        
        # Save annotations
        label_file = dataset_dir / "labels" / "train" / f"{Path(original_img).stem}.txt"
        with open(label_file, 'w') as f:
            f.write('\n'.join(yolo_annotations))
        
        print(f"  ✅ Saved {len(boxes)} annotations")
        total_annotations += len(boxes)
        
        # Create visualization
        vis_img = img.copy()
        for i, (x, y, w, h) in enumerate(boxes):
            cv2.rectangle(vis_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(vis_img, f'Q{i+1}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imwrite(f"fixed_visualization_{Path(original_img).stem}.jpg", vis_img)
        print(f"  📊 Visualization saved: fixed_visualization_{Path(original_img).stem}.jpg")
    
    # Create data.yaml
    data_yaml = {
        'path': str(dataset_dir.absolute()),
        'train': 'images/train',
        'val': 'images/train',  # Using same for validation (small dataset)
        'nc': 1,
        'names': ['question_region']
    }
    
    with open(dataset_dir / "data.yaml", 'w') as f:
        yaml.dump(data_yaml, f)
    
    print(f"\n🎯 Dataset Creation Complete!")
    print(f"   Total annotations: {total_annotations}")
    print(f"   Dataset location: {dataset_dir}")
    
    return dataset_dir


def train_fixed_model(dataset_dir):
    """Train YOLO model with fixed dataset."""
    
    print("\n🏋️ Training Fixed YOLO Model")
    print("=" * 40)
    
    try:
        # Initialize YOLO model
        model = YOLO("yolov8n.pt")
        
        # Train the model
        results = model.train(
            data=str(dataset_dir / "data.yaml"),
            epochs=50,  # Fewer epochs since we have limited data
            imgsz=640,
            batch=2,    # Small batch for limited data
            name="fixed_question_detector",
            patience=15,
            save_period=10
        )
        
        # Get the best model path
        model_path = Path("runs/detect/fixed_question_detector/weights/best.pt")
        
        print(f"\n🎉 Training completed!")
        print(f"📁 Best model saved: {model_path}")
        
        return str(model_path)
        
    except Exception as e:
        print(f"❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_fixed_model(model_path):
    """Test the fixed model."""
    
    print(f"\n🧪 Testing Fixed Model")
    print("=" * 40)
    
    if not model_path or not Path(model_path).exists():
        print("❌ No valid model path")
        return
    
    # Load the trained model
    model = YOLO(model_path)
    
    # Test on both images
    for img_path in ["1.jpg", "2.jpg"]:
        if not Path(img_path).exists():
            print(f"❌ Image not found: {img_path}")
            continue
            
        print(f"\n📸 Testing on: {img_path}")
        
        # Run inference
        results = model(img_path, conf=0.1)  # Lower confidence threshold
        
        # Process results
        if len(results) > 0 and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            print(f"  ✅ Detected {len(boxes)} regions")
            
            for i, box in enumerate(boxes):
                conf = box.conf[0].item()
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                print(f"    Region {i+1}: confidence={conf:.3f}, bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
        else:
            print(f"  ❌ No regions detected")
        
        # Save result image
        result_img = results[0].plot()
        output_path = f"fixed_model_result_{Path(img_path).stem}.jpg"
        cv2.imwrite(output_path, result_img)
        print(f"  💾 Result saved: {output_path}")


def main():
    """Main function to fix extraction and retrain."""
    
    print("🔧 FIXING EXTRACTION AND RETRAINING YOLO")
    print("=" * 60)
    
    # Step 1: Create fixed dataset
    dataset_dir = create_yolo_dataset_fixed()
    
    # Step 2: Train model
    model_path = train_fixed_model(dataset_dir)
    
    # Step 3: Test model
    test_fixed_model(model_path)
    
    print(f"\n" + "=" * 60)
    print(f"🎉 FIXED TRAINING COMPLETED!")
    print("=" * 60)
    
    if model_path:
        print(f"\n✅ SUCCESS:")
        print(f"   📦 Fixed dataset created with robust extraction")
        print(f"   🤖 New model trained: {model_path}")
        print(f"   🧪 Test results saved as fixed_model_result_*.jpg")
        
        print(f"\n🚀 NEXT STEPS:")
        print(f"   1. Check fixed_model_result_*.jpg for detection quality")
        print(f"   2. Use model path: {model_path}")
        print(f"   3. Update your pipeline to use this model!")
    else:
        print(f"\n❌ TRAINING FAILED")
        print(f"   Please check the error messages above")


if __name__ == "__main__":
    main()