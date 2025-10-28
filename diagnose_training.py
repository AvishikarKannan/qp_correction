#!/usr/bin/env python3
"""
Diagnose YOLO training issues
"""

import os
from pathlib import Path
import cv2
import yaml


def diagnose_training_issues():
    """Check what went wrong with YOLO training."""
    
    print("🔍 DIAGNOSING YOLO TRAINING ISSUES")
    print("=" * 50)
    
    # Check 1: Look for marked images
    print("\n1. CHECKING FOR MARKED IMAGES")
    print("-" * 30)
    
    marked_files = ["1_marked.jpg", "2_marked.jpg"]
    found_marked = []
    
    for file in marked_files:
        if Path(file).exists():
            print(f"✅ Found: {file}")
            found_marked.append(file)
        else:
            print(f"❌ Missing: {file}")
    
    if not found_marked:
        print("\n🚨 ISSUE FOUND: No marked images!")
        print("SOLUTION:")
        print("1. Create 1_marked.jpg and 2_marked.jpg")
        print("2. Draw GREEN bounding boxes around question regions")
        print("3. Re-run: python extract_annotations_from_marked_images.py")
        return
    
    # Check 2: Look for dataset
    print("\n2. CHECKING DATASET CREATION")
    print("-" * 30)
    
    dataset_paths = [
        "datasets/custom_question_detection",
        "datasets/question_paper_detection"
    ]
    
    dataset_found = None
    for path in dataset_paths:
        if Path(path).exists():
            dataset_found = path
            print(f"✅ Found dataset: {path}")
            break
    
    if not dataset_found:
        print("❌ No dataset found")
        print("Re-run: python extract_annotations_from_marked_images.py")
        return
    
    # Check 3: Examine dataset contents
    print(f"\n3. EXAMINING DATASET: {dataset_found}")
    print("-" * 30)
    
    dataset_dir = Path(dataset_found)
    
    # Check images
    train_images = list((dataset_dir / "images" / "train").glob("*.jpg"))
    print(f"Training images: {len(train_images)}")
    
    # Check labels
    train_labels = list((dataset_dir / "labels" / "train").glob("*.txt"))
    print(f"Training labels: {len(train_labels)}")
    
    if len(train_images) == 0:
        print("🚨 ISSUE: No training images!")
        return
    
    if len(train_labels) == 0:
        print("🚨 ISSUE: No training labels!")
        return
    
    # Check label contents
    print("\nLabel file contents:")
    for label_file in train_labels[:2]:  # Check first 2
        print(f"\n📄 {label_file.name}:")
        try:
            with open(label_file, 'r') as f:
                content = f.read().strip()
                if content:
                    lines = content.split('\n')
                    print(f"   {len(lines)} annotations")
                    for i, line in enumerate(lines[:3]):  # Show first 3
                        print(f"   {i+1}: {line}")
                    if len(lines) > 3:
                        print(f"   ... and {len(lines)-3} more")
                else:
                    print("   ❌ EMPTY LABEL FILE!")
        except Exception as e:
            print(f"   ❌ Error reading: {e}")
    
    # Check 4: Training results
    print(f"\n4. CHECKING TRAINING RESULTS")
    print("-" * 30)
    
    model_paths = [
        "runs/detect/custom_question_detector/weights/best.pt",
        "runs/detect/question_paper_model/weights/best.pt"
    ]
    
    model_found = None
    for path in model_paths:
        if Path(path).exists():
            model_found = path
            print(f"✅ Found model: {path}")
            
            # Check model size
            size_mb = Path(path).stat().st_size / (1024 * 1024)
            print(f"   Model size: {size_mb:.1f} MB")
            
            # Check training results
            results_dir = Path(path).parent.parent
            if (results_dir / "results.csv").exists():
                print(f"   ✅ Training results available")
            break
    
    if not model_found:
        print("❌ No trained model found")
        return
    
    print(f"\n5. TESTING MODEL DETECTION")
    print("-" * 30)
    
    # Quick test with very low confidence
    from ultralytics import YOLO
    
    try:
        model = YOLO(model_found)
        
        for img in ["1.jpg", "2.jpg"]:
            if Path(img).exists():
                print(f"\nTesting {img} with very low confidence...")
                
                # Try extremely low confidence
                results = model(img, conf=0.001, verbose=False)
                boxes = results[0].boxes
                
                if boxes is not None and len(boxes) > 0:
                    print(f"   ✅ Found {len(boxes)} detections at conf=0.001")
                    for i, box in enumerate(boxes):
                        conf = box.conf[0].item()
                        print(f"      Detection {i+1}: confidence {conf:.4f}")
                else:
                    print(f"   ❌ No detections even at conf=0.001")
    
    except Exception as e:
        print(f"❌ Error testing model: {e}")


if __name__ == "__main__":
    diagnose_training_issues()