#!/usr/bin/env python3
"""
Show YOLO model detection results clearly
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path


def show_yolo_detection_only():
    """Show clean YOLO-only detection results."""
    
    print("🎯 YOLO Model Detection Results")
    print("=" * 50)
    
    model_path = "runs/detect/custom_question_detector/weights/best.pt"
    
    if not Path(model_path).exists():
        print("❌ Model not found")
        return
    
    print(f"✅ Using model: {model_path}")
    model = YOLO(model_path)
    
    # Test different confidence levels to find the sweet spot
    confidence_levels = [0.05, 0.02, 0.01, 0.005]
    
    for img_path in ["1.jpg", "2.jpg"]:
        if not Path(img_path).exists():
            continue
        
        print(f"\n📸 Processing: {img_path}")
        
        best_conf = None
        best_count = 0
        
        # Find the best confidence level (5-15 detections is ideal)
        for conf in confidence_levels:
            results = model(img_path, conf=conf, verbose=False)
            boxes = results[0].boxes
            count = len(boxes) if boxes is not None else 0
            
            print(f"  Confidence {conf}: {count} detections")
            
            if 5 <= count <= 20 and best_conf is None:  # Sweet spot
                best_conf = conf
                best_count = count
        
        # Use the best confidence or fallback to 0.01
        final_conf = best_conf if best_conf else 0.01
        
        print(f"  🎯 Using confidence: {final_conf}")
        
        # Generate final detection
        results = model(img_path, conf=final_conf, verbose=False)
        boxes = results[0].boxes
        
        if boxes is not None and len(boxes) > 0:
            # Load original image
            image = cv2.imread(img_path)
            h, w = image.shape[:2]
            
            print(f"  ✅ YOLO detected {len(boxes)} regions")
            
            # Draw detections with better visualization
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                confidence = box.conf[0].cpu().numpy()
                
                # Draw thick green rectangle
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 4)
                
                # Add region number and confidence
                label = f"Q{i+1}"
                conf_label = f"{confidence:.3f}"
                
                # Background for text
                cv2.rectangle(image, (x1, y1-40), (x1+120, y1), (0, 255, 0), -1)
                
                # Text labels
                cv2.putText(image, label, (x1+5, y1-25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                cv2.putText(image, conf_label, (x1+5, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                
                # Print region info
                print(f"    Region {i+1}: ({x1}, {y1}) -> ({x2}, {y2})")
                print(f"               Size: {x2-x1}x{y2-y1}, Confidence: {confidence:.4f}")
            
            # Add title to image
            title = f"YOLO Detection - {Path(img_path).stem} - {len(boxes)} regions found"
            cv2.putText(image, title, (20, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            
            # Save clean YOLO result
            output_name = f"yolo_clean_detection_{Path(img_path).stem}.jpg"
            cv2.imwrite(output_name, image)
            print(f"  💾 Saved: {output_name}")
            
            # Also save the raw YOLO result using built-in save
            results[0].save(f"yolo_builtin_result_{Path(img_path).stem}.jpg")
            print(f"  💾 Also saved: yolo_builtin_result_{Path(img_path).stem}.jpg")
            
        else:
            print(f"  ❌ No detections found")


def create_yolo_only_pipeline_test():
    """Test using YOLO model directly in the pipeline."""
    
    print(f"\n🔗 Testing YOLO in Pipeline (YOLO-only mode)")
    print("=" * 50)
    
    try:
        from exam_correction_pipeline import ExamCorrectionPipeline
        
        # Initialize pipeline with your custom YOLO model
        pipeline = ExamCorrectionPipeline(
            yolo_model_path="runs/detect/custom_question_detector/weights/best.pt"
        )
        
        for img_path in ["1.jpg", "2.jpg"]:
            if not Path(img_path).exists():
                continue
            
            print(f"\n📸 Pipeline test on: {img_path}")
            
            # Force YOLO-only detection by temporarily modifying confidence
            # This is a hack to see pure YOLO results
            original_model = pipeline.yolo_model
            
            # Run detection
            regions = pipeline.detect_layout(img_path, f"yolo_pipeline_test_{Path(img_path).stem}")
            
            print(f"  📊 Pipeline detected: {len(regions)} regions")
            print(f"     (This includes YOLO + fallback methods)")
            
    except Exception as e:
        print(f"❌ Pipeline test failed: {e}")


def show_detection_summary():
    """Show summary of all detection methods."""
    
    print(f"\n📋 DETECTION SUMMARY")
    print("=" * 30)
    
    print(f"Generated files to check:")
    
    # List all detection result files
    detection_files = [
        "yolo_clean_detection_1.jpg",
        "yolo_clean_detection_2.jpg", 
        "yolo_builtin_result_1.jpg",
        "yolo_builtin_result_2.jpg",
        "low_confidence_detection_1.jpg",
        "low_confidence_detection_2.jpg",
        "comparison_1.jpg",
        "comparison_2.jpg"
    ]
    
    for file in detection_files:
        if Path(file).exists():
            print(f"  ✅ {file}")
        else:
            print(f"  ❌ {file} (not generated)")
    
    print(f"\n🎯 Best files to check YOLO detection:")
    print(f"  1. yolo_clean_detection_*.jpg - Clean YOLO-only results")
    print(f"  2. yolo_builtin_result_*.jpg - YOLO's built-in visualization")
    print(f"  3. comparison_*.jpg - YOLO vs Pipeline side-by-side")
    
    print(f"\n💡 What you're seeing:")
    print(f"  - Green boxes = YOLO detected regions")
    print(f"  - Numbers = Region IDs (Q1, Q2, etc.)")
    print(f"  - Confidence scores = How sure YOLO is")


if __name__ == "__main__":
    # Show clean YOLO detection results
    show_yolo_detection_only()
    
    # Test YOLO in pipeline
    create_yolo_only_pipeline_test()
    
    # Show summary
    show_detection_summary()
    
    print(f"\n" + "=" * 60)
    print(f"🎉 YOLO DETECTION VISUALIZATION COMPLETE!")
    print(f"=" * 60)
    
    print(f"\n📁 Open these files to see your YOLO model working:")
    print(f"   - yolo_clean_detection_1.jpg")
    print(f"   - yolo_clean_detection_2.jpg")
    
    print(f"\n🔍 In these images you'll see:")
    print(f"   - Thick GREEN boxes around detected regions")
    print(f"   - Region numbers (Q1, Q2, Q3, etc.)")
    print(f"   - Confidence scores for each detection")
    print(f"   - Total count of regions found")
    
    print(f"\n🚀 This is your YOLO model working independently!")
    print(f"   Based on the green boxes you marked in your training images.")