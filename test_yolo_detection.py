#!/usr/bin/env python3
"""
Test YOLO model detection on original images
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt


def test_yolo_model_detection():
    """Test the trained YOLO model on original images."""
    
    print("🧪 Testing YOLO Model Detection")
    print("=" * 50)
    
    # Find the trained model
    model_paths = [
        "runs/detect/custom_question_detector/weights/best.pt",
        "runs/detect/question_paper_model/weights/best.pt",
        "runs/detect/train/weights/best.pt"
    ]
    
    model_path = None
    for path in model_paths:
        if Path(path).exists():
            model_path = path
            break
    
    if not model_path:
        print("❌ No trained model found!")
        print("Expected locations:")
        for path in model_paths:
            print(f"   - {path}")
        print("\nRun the training script first:")
        print("   python extract_annotations_from_marked_images.py")
        return
    
    print(f"✅ Found model: {model_path}")
    
    # Load the model
    try:
        model = YOLO(model_path)
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Test images
    test_images = ["1.jpg", "2.jpg"]
    
    for img_path in test_images:
        if not Path(img_path).exists():
            print(f"❌ Image not found: {img_path}")
            continue
        
        print(f"\n📸 Testing on: {img_path}")
        
        # Test with different confidence thresholds
        confidence_levels = [0.1, 0.25, 0.5]
        
        for conf in confidence_levels:
            print(f"\n  🎯 Confidence threshold: {conf}")
            
            # Run detection
            results = model(img_path, conf=conf, verbose=False)
            
            # Get detection results
            boxes = results[0].boxes
            
            if boxes is not None and len(boxes) > 0:
                print(f"    ✅ Detected {len(boxes)} regions")
                
                # Create visualization
                image = cv2.imread(img_path)
                
                for i, box in enumerate(boxes):
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    confidence = box.conf[0].cpu().numpy()
                    
                    # Draw bounding box
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    
                    # Add label
                    label = f"Q{i+1}: {confidence:.2f}"
                    cv2.putText(image, label, (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    print(f"      Region {i+1}: ({x1}, {y1}) -> ({x2}, {y2}) "
                          f"Size: {x2-x1}x{y2-y1}, Conf: {confidence:.3f}")
                
                # Save result
                output_name = f"yolo_detection_{Path(img_path).stem}_conf{conf}.jpg"
                cv2.imwrite(output_name, image)
                print(f"    💾 Saved: {output_name}")
                
                # If we found detections, no need to try lower confidence
                break
            else:
                print(f"    ❌ No detections at confidence {conf}")
    
    print(f"\n🎉 Testing completed!")
    print(f"Check the generated images: yolo_detection_*.jpg")


def compare_with_original_pipeline():
    """Compare YOLO detection with the original pipeline detection."""
    
    print("\n🔄 Comparing YOLO vs Original Pipeline")
    print("=" * 50)
    
    # Find trained model
    model_path = None
    model_paths = [
        "runs/detect/custom_question_detector/weights/best.pt",
        "runs/detect/question_paper_model/weights/best.pt"
    ]
    
    for path in model_paths:
        if Path(path).exists():
            model_path = path
            break
    
    if not model_path:
        print("❌ No trained YOLO model found for comparison")
        return
    
    # Load YOLO model
    yolo_model = YOLO(model_path)
    
    # Load original pipeline
    try:
        from exam_correction_pipeline import ExamCorrectionPipeline
        pipeline = ExamCorrectionPipeline(yolo_model_path=model_path)
    except Exception as e:
        print(f"❌ Error loading pipeline: {e}")
        return
    
    for img_path in ["1.jpg", "2.jpg"]:
        if not Path(img_path).exists():
            continue
        
        print(f"\n📸 Comparing detection on: {img_path}")
        
        # YOLO detection
        yolo_results = yolo_model(img_path, conf=0.25, verbose=False)
        yolo_boxes = yolo_results[0].boxes
        yolo_count = len(yolo_boxes) if yolo_boxes is not None else 0
        
        # Pipeline detection (with YOLO + fallback)
        pipeline_regions = pipeline.detect_layout(img_path, f"comparison_output_{Path(img_path).stem}")
        pipeline_count = len(pipeline_regions)
        
        print(f"  🤖 YOLO only: {yolo_count} regions")
        print(f"  🔧 Pipeline (YOLO + fallback): {pipeline_count} regions")
        
        # Create side-by-side comparison
        create_comparison_image(img_path, yolo_results, pipeline_regions)


def create_comparison_image(img_path: str, yolo_results, pipeline_regions):
    """Create side-by-side comparison of YOLO vs Pipeline detection."""
    
    # Load original image
    original = cv2.imread(img_path)
    h, w = original.shape[:2]
    
    # Create two copies for comparison
    yolo_img = original.copy()
    pipeline_img = original.copy()
    
    # Draw YOLO detections
    yolo_boxes = yolo_results[0].boxes
    if yolo_boxes is not None:
        for i, box in enumerate(yolo_boxes):
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = box.conf[0].cpu().numpy()
            
            cv2.rectangle(yolo_img, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(yolo_img, f"Y{i+1}:{conf:.2f}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Draw Pipeline detections
    for i, region in enumerate(pipeline_regions):
        bbox = region['bbox']
        x1, y1, x2, y2 = bbox
        
        cv2.rectangle(pipeline_img, (x1, y1), (x2, y2), (255, 0, 0), 3)
        cv2.putText(pipeline_img, f"P{i+1}", (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    # Create side-by-side comparison
    comparison = np.hstack([yolo_img, pipeline_img])
    
    # Add labels
    cv2.putText(comparison, "YOLO Detection", (50, 50), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
    cv2.putText(comparison, "Pipeline Detection", (w + 50, 50), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)
    
    # Save comparison
    output_name = f"comparison_{Path(img_path).stem}.jpg"
    cv2.imwrite(output_name, comparison)
    print(f"  📊 Comparison saved: {output_name}")


def analyze_detection_quality():
    """Analyze the quality of detections."""
    
    print("\n📊 Detection Quality Analysis")
    print("=" * 40)
    
    # Check if detection result images exist
    detection_files = list(Path(".").glob("yolo_detection_*.jpg"))
    
    if not detection_files:
        print("❌ No detection result images found")
        print("Run the detection test first")
        return
    
    print(f"✅ Found {len(detection_files)} detection result images")
    
    for img_file in detection_files:
        print(f"\n📸 {img_file.name}")
        
        # Load and analyze the image
        img = cv2.imread(str(img_file))
        if img is None:
            continue
        
        # Convert to RGB for analysis
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Count green pixels (detection boxes)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, (40, 50, 50), (80, 255, 255))
        green_pixels = np.sum(green_mask > 0)
        
        if green_pixels > 1000:  # Significant green content (detection boxes)
            print(f"  ✅ Contains detection boxes")
        else:
            print(f"  ❌ No detection boxes visible")
    
    print(f"\n💡 Tips for reviewing results:")
    print(f"  - Green boxes = YOLO detections")
    print(f"  - Check if boxes cover complete question regions")
    print(f"  - Look for missed questions or false positives")
    print(f"  - Compare different confidence levels")


def main():
    """Main function to test YOLO detection."""
    
    # Test YOLO model detection
    test_yolo_model_detection()
    
    # Compare with original pipeline
    compare_with_original_pipeline()
    
    # Analyze detection quality
    analyze_detection_quality()
    
    print(f"\n" + "=" * 60)
    print(f"🎯 YOLO DETECTION TEST COMPLETE")
    print(f"=" * 60)
    
    print(f"\n📁 Generated files:")
    print(f"  - yolo_detection_*.jpg (YOLO detection results)")
    print(f"  - comparison_*.jpg (YOLO vs Pipeline comparison)")
    
    print(f"\n🔍 How to review:")
    print(f"  1. Open the yolo_detection_*.jpg files")
    print(f"  2. Check if green boxes cover the right regions")
    print(f"  3. Look at comparison_*.jpg to see YOLO vs Pipeline")
    print(f"  4. If YOLO works well, integrate it into your pipeline")
    
    print(f"\n🚀 Next steps:")
    print(f"  - If detection looks good: Use the trained model")
    print(f"  - If detection needs improvement: Add more marked images")
    print(f"  - If detection is poor: Check your marked images quality")


if __name__ == "__main__":
    main()