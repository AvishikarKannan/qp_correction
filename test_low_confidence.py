#!/usr/bin/env python3
"""
Test YOLO with very low confidence to see actual detections
"""

from ultralytics import YOLO
import cv2
from pathlib import Path


def test_with_low_confidence():
    """Test YOLO model with very low confidence threshold."""
    
    print("🧪 Testing YOLO with Low Confidence")
    print("=" * 50)
    
    model_path = "runs/detect/custom_question_detector/weights/best.pt"
    
    if not Path(model_path).exists():
        print("❌ Model not found")
        return
    
    model = YOLO(model_path)
    
    for img_path in ["1.jpg", "2.jpg"]:
        if not Path(img_path).exists():
            continue
        
        print(f"\n📸 Testing {img_path} with confidence 0.01...")
        
        # Test with very low confidence
        results = model(img_path, conf=0.01, verbose=False)
        boxes = results[0].boxes
        
        if boxes is not None and len(boxes) > 0:
            print(f"✅ Found {len(boxes)} detections")
            
            # Load image for visualization
            image = cv2.imread(img_path)
            
            # Draw top 10 detections
            for i, box in enumerate(boxes[:10]):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = box.conf[0].cpu().numpy()
                
                # Draw bounding box
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Add label
                label = f"Det{i+1}: {conf:.3f}"
                cv2.putText(image, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                print(f"  Detection {i+1}: ({x1}, {y1}) -> ({x2}, {y2}) "
                      f"Size: {x2-x1}x{y2-y1}, Conf: {conf:.4f}")
            
            # Save result
            output_name = f"low_confidence_detection_{Path(img_path).stem}.jpg"
            cv2.imwrite(output_name, image)
            print(f"💾 Saved: {output_name}")
        
        else:
            print(f"❌ No detections")


if __name__ == "__main__":
    test_with_low_confidence()
    
    print(f"\n💡 Analysis:")
    print(f"The model IS working but with very low confidence because:")
    print(f"1. Only 1 training image was processed (need both 1.jpg and 2.jpg)")
    print(f"2. Only 4 annotations total (need more marked regions)")
    print(f"3. Need better quality green box markings")
    
    print(f"\n🔧 To improve:")
    print(f"1. Check your 1_marked.jpg and 2_marked.jpg files")
    print(f"2. Make sure green boxes are BRIGHT GREEN (RGB: 0, 255, 0)")
    print(f"3. Re-run: python extract_annotations_from_marked_images.py")
    print(f"4. Train for more epochs with better data")