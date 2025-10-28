#!/usr/bin/env python3
"""
Extract YOLO annotations from images with green bounding boxes
"""

import cv2
import numpy as np
from pathlib import Path
import json
from typing import List, Tuple, Dict
from ultralytics import YOLO
import yaml


class GreenBoxAnnotationExtractor:
    """Extract annotations from images with green bounding boxes."""
    
    def __init__(self):
        self.green_color_ranges = [
            # Different shades of green in HSV
            ((40, 50, 50), (80, 255, 255)),    # Standard green
            ((35, 40, 40), (85, 255, 255)),    # Broader green range
            ((30, 30, 30), (90, 255, 255)),    # Even broader range
        ]
        
    def extract_green_boxes(self, image_path: str) -> List[Tuple[int, int, int, int]]:
        """Extract green bounding boxes from an image."""
        print(f"🔍 Extracting green boxes from: {image_path}")
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        h, w = image.shape[:2]
        print(f"  Image size: {w}x{h}")
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Create mask for green colors
        green_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        
        for lower_green, upper_green in self.green_color_ranges:
            mask = cv2.inRange(hsv, lower_green, upper_green)
            green_mask = cv2.bitwise_or(green_mask, mask)
        
        # Morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours of green regions
        contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Extract bounding boxes
        boxes = []
        for contour in contours:
            # Get bounding rectangle
            x, y, width, height = cv2.boundingRect(contour)
            
            # Filter by size (should be reasonably sized boxes)
            area = width * height
            if area > 1000 and width > 50 and height > 20:  # Minimum size for annotation boxes
                
                # Check if it's likely a bounding box (rectangular shape)
                contour_area = cv2.contourArea(contour)
                rect_area = width * height
                
                # If the contour fills most of the rectangle, it's likely a box outline
                if contour_area < rect_area * 0.3:  # Hollow rectangle (outline only)
                    boxes.append((x, y, width, height))
                    print(f"    Found box: ({x}, {y}, {width}, {height}) - Area: {area}")
        
        print(f"  ✅ Extracted {len(boxes)} green boxes")
        return boxes
    
    def visualize_extracted_boxes(self, image_path: str, boxes: List[Tuple[int, int, int, int]], 
                                 output_path: str):
        """Create visualization of extracted boxes."""
        image = cv2.imread(image_path)
        
        for i, (x, y, w, h) in enumerate(boxes):
            # Draw extracted box in blue
            cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)
            
            # Add label
            cv2.putText(image, f'Box {i+1}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (255, 0, 0), 2)
        
        cv2.imwrite(output_path, image)
        print(f"  📊 Visualization saved: {output_path}")
    
    def convert_to_yolo_format(self, boxes: List[Tuple[int, int, int, int]], 
                              image_width: int, image_height: int, 
                              class_id: int = 0) -> List[str]:
        """Convert bounding boxes to YOLO format."""
        yolo_annotations = []
        
        for x, y, w, h in boxes:
            # Convert to YOLO format (normalized center_x, center_y, width, height)
            center_x = (x + w / 2) / image_width
            center_y = (y + h / 2) / image_height
            norm_width = w / image_width
            norm_height = h / image_height
            
            # YOLO format: class_id center_x center_y width height
            yolo_line = f"{class_id} {center_x:.6f} {center_y:.6f} {norm_width:.6f} {norm_height:.6f}"
            yolo_annotations.append(yolo_line)
        
        return yolo_annotations
    
    def create_training_dataset(self, marked_images: Dict[str, str], 
                               original_images: Dict[str, str],
                               dataset_name: str = "custom_question_detection"):
        """Create a complete training dataset from marked images."""
        
        print("🚀 Creating Training Dataset from Marked Images")
        print("=" * 60)
        
        # Setup dataset directory
        dataset_dir = Path(f"datasets/{dataset_name}")
        
        # Create directory structure
        dirs = [
            dataset_dir / "images" / "train",
            dataset_dir / "images" / "val",
            dataset_dir / "labels" / "train", 
            dataset_dir / "labels" / "val"
        ]
        
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        print(f"📁 Dataset directory created: {dataset_dir}")
        
        # Process each marked image
        all_annotations = []
        
        for original_name, marked_path in marked_images.items():
            print(f"\n📸 Processing: {original_name}")
            
            # Extract green boxes from marked image
            boxes = self.extract_green_boxes(marked_path)
            
            if not boxes:
                print(f"  ⚠️  No green boxes found in {marked_path}")
                continue
            
            # Get original image path
            original_path = original_images.get(original_name)
            if not original_path or not Path(original_path).exists():
                print(f"  ❌ Original image not found: {original_path}")
                continue
            
            # Load original image to get dimensions
            original_img = cv2.imread(original_path)
            h, w = original_img.shape[:2]
            
            # Convert boxes to YOLO format
            yolo_annotations = self.convert_to_yolo_format(boxes, w, h, class_id=0)
            
            # Copy original image to dataset
            img_filename = f"{Path(original_name).stem}.jpg"
            dest_img_path = dataset_dir / "images" / "train" / img_filename
            cv2.imwrite(str(dest_img_path), original_img)
            
            # Save YOLO annotations
            label_filename = f"{Path(original_name).stem}.txt"
            label_path = dataset_dir / "labels" / "train" / label_filename
            
            with open(label_path, 'w') as f:
                f.write('\n'.join(yolo_annotations))
            
            print(f"  ✅ Saved {len(yolo_annotations)} annotations")
            
            # Create visualization
            vis_path = dataset_dir / f"visualization_{Path(original_name).stem}.jpg"
            self.visualize_extracted_boxes(marked_path, boxes, str(vis_path))
            
            all_annotations.extend(yolo_annotations)
        
        # Create dataset configuration
        self.create_dataset_config(dataset_dir, dataset_name)
        
        print(f"\n🎯 Dataset Creation Complete!")
        print(f"   Total annotations: {len(all_annotations)}")
        print(f"   Dataset location: {dataset_dir}")
        
        return dataset_dir
    
    def create_dataset_config(self, dataset_dir: Path, dataset_name: str):
        """Create YOLO dataset configuration file."""
        
        config = {
            'path': str(dataset_dir.absolute()),
            'train': 'images/train',
            'val': 'images/train',  # Use same for validation (small dataset)
            'nc': 1,  # Number of classes
            'names': ['question_region']  # Class names
        }
        
        config_path = dataset_dir / "data.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        print(f"  📋 Dataset config created: {config_path}")
    
    def train_model_from_annotations(self, dataset_dir: Path, 
                                   epochs: int = 100, 
                                   model_size: str = "yolov8n.pt"):
        """Train YOLOv8 model using the extracted annotations."""
        
        print(f"\n🏋️ Training YOLOv8 Model")
        print("=" * 40)
        
        # Load model
        model = YOLO(model_size)
        
        # Train
        results = model.train(
            data=str(dataset_dir / "data.yaml"),
            epochs=epochs,
            imgsz=640,
            batch=4,  # Small batch for limited data
            patience=20,
            save=True,
            plots=True,
            name="custom_question_detector",
            project="runs/detect"
        )
        
        print("🎉 Training completed!")
        model_path = "runs/detect/custom_question_detector/weights/best.pt"
        print(f"📁 Best model saved: {model_path}")
        
        return model_path
    
    def test_trained_model(self, model_path: str, test_images: List[str]):
        """Test the trained model on images."""
        
        print(f"\n🧪 Testing Trained Model")
        print("=" * 30)
        
        if not Path(model_path).exists():
            print(f"❌ Model not found: {model_path}")
            return
        
        model = YOLO(model_path)
        
        for img_path in test_images:
            if Path(img_path).exists():
                print(f"\n📸 Testing on: {img_path}")
                
                # Run inference
                results = model(img_path, conf=0.3)
                
                # Save results
                output_path = f"trained_model_result_{Path(img_path).stem}.jpg"
                results[0].save(output_path)
                
                # Print detection info
                boxes = results[0].boxes
                if boxes is not None and len(boxes) > 0:
                    print(f"  ✅ Detected {len(boxes)} regions")
                    for i, box in enumerate(boxes):
                        conf = box.conf[0].item()
                        print(f"     Region {i+1}: confidence {conf:.3f}")
                else:
                    print(f"  ❌ No regions detected")
                
                print(f"  💾 Result saved: {output_path}")


def main():
    """Main function to demonstrate the annotation extraction process."""
    
    print("🎯 Green Box Annotation Extractor")
    print("=" * 50)
    print("\nThis tool will:")
    print("1. Extract green bounding boxes from your marked images")
    print("2. Convert them to YOLO format annotations")
    print("3. Create a training dataset")
    print("4. Train a custom YOLOv8 model")
    print("5. Test the model on your original images")
    
    # Initialize extractor
    extractor = GreenBoxAnnotationExtractor()
    
    # Example usage - you'll replace these with your actual file paths
    marked_images = {
        "1.jpg": "1_marked.jpg",  # original_name: marked_image_path
        "2.jpg": "2_marked.jpg"
    }
    
    original_images = {
        "1.jpg": "1.jpg",  # original_name: original_image_path
        "2.jpg": "2.jpg"
    }
    
    # Check if marked images exist
    available_marked = {}
    available_original = {}
    
    for orig_name, marked_path in marked_images.items():
        if Path(marked_path).exists():
            available_marked[orig_name] = marked_path
            available_original[orig_name] = original_images[orig_name]
            print(f"✅ Found marked image: {marked_path}")
        else:
            print(f"❌ Marked image not found: {marked_path}")
    
    if not available_marked:
        print("\n⚠️  No marked images found!")
        print("\nTo use this tool:")
        print("1. Create marked versions of your images (1_marked.jpg, 2_marked.jpg)")
        print("2. Draw green bounding boxes around question regions")
        print("3. Save the images and run this script again")
        return
    
    # Create training dataset
    dataset_dir = extractor.create_training_dataset(
        available_marked, 
        available_original,
        "custom_question_detection"
    )
    
    # Train model
    model_path = extractor.train_model_from_annotations(
        dataset_dir, 
        epochs=50,  # Reduced for quick testing
        model_size="yolov8n.pt"
    )
    
    # Test model
    test_images = list(available_original.values())
    extractor.test_trained_model(model_path, test_images)
    
    print("\n" + "=" * 60)
    print("🎉 ANNOTATION EXTRACTION COMPLETE!")
    print("=" * 60)
    print(f"\n📁 Files created:")
    print(f"   Dataset: {dataset_dir}")
    print(f"   Model: {model_path}")
    print(f"   Test results: trained_model_result_*.jpg")
    
    print(f"\n🚀 Next steps:")
    print(f"   1. Review the test results")
    print(f"   2. If good, integrate with main pipeline:")
    print(f"      pipeline = ExamCorrectionPipeline(yolo_model_path='{model_path}')")


if __name__ == "__main__":
    main()