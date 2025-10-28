#!/usr/bin/env python3
"""
YOLOv8 Fine-tuning Guide for Question Paper Layout Detection

This script provides a complete workflow for fine-tuning YOLOv8 
on your specific question paper layouts.
"""

import os
import yaml
import json
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import shutil


class YOLOFineTuner:
    """Class to handle YOLOv8 fine-tuning for question paper layouts."""
    
    def __init__(self, project_name="question_paper_detection"):
        self.project_name = project_name
        self.dataset_dir = Path(f"datasets/{project_name}")
        self.setup_directories()
    
    def setup_directories(self):
        """Create the required directory structure for YOLO training."""
        print("Setting up directory structure...")
        
        # Create main directories
        dirs = [
            self.dataset_dir / "images" / "train",
            self.dataset_dir / "images" / "val", 
            self.dataset_dir / "images" / "test",
            self.dataset_dir / "labels" / "train",
            self.dataset_dir / "labels" / "val",
            self.dataset_dir / "labels" / "test"
        ]
        
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"  Created: {dir_path}")
    
    def create_dataset_config(self, class_names=None):
        """Create the dataset configuration YAML file."""
        if class_names is None:
            class_names = [
                'question_text',      # Main question text area
                'answer_area',        # Student answer writing area  
                'multiple_choice',    # Multiple choice options
                'question_number',    # Question number box
                'instruction_text',   # Instructions or headers
                'diagram_area',       # Diagrams or figures
                'student_info'        # Student name/roll number area
            ]
        
        config = {
            'path': str(self.dataset_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val', 
            'test': 'images/test',
            'nc': len(class_names),  # number of classes
            'names': class_names
        }
        
        config_path = self.dataset_dir / "dataset.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        print(f"Dataset config created: {config_path}")
        print(f"Classes: {class_names}")
        return config_path
    
    def prepare_images_for_annotation(self, image_paths):
        """Copy images to the dataset directory for annotation."""
        print("Preparing images for annotation...")
        
        train_dir = self.dataset_dir / "images" / "train"
        
        for i, img_path in enumerate(image_paths):
            if Path(img_path).exists():
                # Copy to train directory with standardized naming
                dest_path = train_dir / f"exam_paper_{i+1:03d}.jpg"
                shutil.copy2(img_path, dest_path)
                print(f"  Copied: {img_path} -> {dest_path}")
            else:
                print(f"  Warning: Image not found: {img_path}")
    
    def create_annotation_template(self):
        """Create a template for manual annotation using our detected regions."""
        print("Creating annotation templates based on current detection...")
        
        from exam_correction_pipeline import ExamCorrectionPipeline
        
        # Initialize pipeline for region detection
        pipeline = ExamCorrectionPipeline()
        
        train_dir = self.dataset_dir / "images" / "train"
        labels_dir = self.dataset_dir / "labels" / "train"
        
        # Process each image in train directory
        for img_path in train_dir.glob("*.jpg"):
            print(f"\nProcessing {img_path.name}...")
            
            # Detect regions using our current pipeline
            detected_regions = pipeline.detect_layout(str(img_path), "temp_regions")
            
            # Load image to get dimensions
            image = cv2.imread(str(img_path))
            h, w = image.shape[:2]
            
            # Convert detected regions to YOLO format
            yolo_annotations = []
            
            for region in detected_regions:
                bbox = region['bbox']
                x1, y1, x2, y2 = bbox
                
                # Convert to YOLO format (normalized center_x, center_y, width, height)
                center_x = (x1 + x2) / 2 / w
                center_y = (y1 + y2) / 2 / h
                width = (x2 - x1) / w
                height = (y2 - y1) / h
                
                # Classify region type based on characteristics
                class_id = self._classify_region(region, image[y1:y2, x1:x2])
                
                yolo_annotations.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")
            
            # Save annotation file
            label_path = labels_dir / f"{img_path.stem}.txt"
            with open(label_path, 'w') as f:
                f.write('\n'.join(yolo_annotations))
            
            print(f"  Created annotation: {label_path}")
            print(f"  Regions annotated: {len(yolo_annotations)}")
            
            # Create visualization
            self._visualize_annotations(str(img_path), yolo_annotations, f"annotated_{img_path.name}")
        
        # Cleanup temp directory
        if Path("temp_regions").exists():
            shutil.rmtree("temp_regions")
    
    def _classify_region(self, region, cropped_image):
        """Classify detected region into appropriate class based on characteristics."""
        bbox = region['bbox']
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        aspect_ratio = width / height
        
        # Simple heuristic classification (you can improve this)
        if height < 50:  # Very thin regions are likely headers/instructions
            return 4  # instruction_text
        elif aspect_ratio > 4:  # Very wide regions are likely question text
            return 0  # question_text  
        elif width < 100 and height < 100:  # Small square regions might be question numbers
            return 3  # question_number
        elif aspect_ratio < 0.5:  # Tall narrow regions might be multiple choice
            return 2  # multiple_choice
        elif width > 200 and height > 100:  # Large regions are likely answer areas
            return 1  # answer_area
        else:
            return 0  # default to question_text
    
    def _visualize_annotations(self, img_path, annotations, output_name):
        """Create visualization of annotations for review."""
        image = cv2.imread(img_path)
        h, w = image.shape[:2]
        
        class_colors = [
            (0, 255, 0),    # question_text - green
            (255, 0, 0),    # answer_area - blue  
            (0, 0, 255),    # multiple_choice - red
            (255, 255, 0),  # question_number - cyan
            (255, 0, 255),  # instruction_text - magenta
            (0, 255, 255),  # diagram_area - yellow
            (128, 128, 128) # student_info - gray
        ]
        
        class_names = [
            'question_text', 'answer_area', 'multiple_choice', 
            'question_number', 'instruction_text', 'diagram_area', 'student_info'
        ]
        
        for annotation in annotations:
            parts = annotation.split()
            class_id = int(parts[0])
            center_x, center_y, width, height = map(float, parts[1:])
            
            # Convert back to pixel coordinates
            x1 = int((center_x - width/2) * w)
            y1 = int((center_y - height/2) * h)
            x2 = int((center_x + width/2) * w)
            y2 = int((center_y + height/2) * h)
            
            # Draw rectangle
            color = class_colors[class_id % len(class_colors)]
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            # Add label
            label = f"{class_names[class_id]}"
            cv2.putText(image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Save visualization
        cv2.imwrite(output_name, image)
        print(f"  Visualization saved: {output_name}")
    
    def split_dataset(self, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
        """Split dataset into train/val/test sets."""
        print("Splitting dataset...")
        
        # Get all images from train directory
        train_dir = self.dataset_dir / "images" / "train"
        all_images = list(train_dir.glob("*.jpg"))
        
        if len(all_images) == 0:
            print("No images found in train directory!")
            return
        
        # Shuffle images
        np.random.shuffle(all_images)
        
        # Calculate split indices
        n_total = len(all_images)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        # Split images
        train_images = all_images[:n_train]
        val_images = all_images[n_train:n_train + n_val]
        test_images = all_images[n_train + n_val:]
        
        # Move images and labels
        self._move_files(train_images, "train", "train")  # Keep in train
        self._move_files(val_images, "train", "val")
        self._move_files(test_images, "train", "test")
        
        print(f"Dataset split complete:")
        print(f"  Train: {len(train_images)} images")
        print(f"  Val: {len(val_images)} images") 
        print(f"  Test: {len(test_images)} images")
    
    def _move_files(self, image_files, from_split, to_split):
        """Move image and label files between splits."""
        if from_split == to_split:
            return  # No need to move
        
        for img_path in image_files:
            # Move image
            dest_img = self.dataset_dir / "images" / to_split / img_path.name
            shutil.move(str(img_path), str(dest_img))
            
            # Move corresponding label
            label_path = self.dataset_dir / "labels" / from_split / f"{img_path.stem}.txt"
            if label_path.exists():
                dest_label = self.dataset_dir / "labels" / to_split / f"{img_path.stem}.txt"
                shutil.move(str(label_path), str(dest_label))
    
    def train_model(self, epochs=100, img_size=640, batch_size=16, pretrained_model="yolov8n.pt"):
        """Train the YOLOv8 model on the prepared dataset."""
        print("Starting YOLOv8 training...")
        
        # Load pretrained model
        model = YOLO(pretrained_model)
        
        # Train the model
        results = model.train(
            data=str(self.dataset_dir / "dataset.yaml"),
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            name=f"{self.project_name}_training",
            project="runs/detect",
            save=True,
            plots=True,
            device='cpu' if not torch.cuda.is_available() else 0
        )
        
        print("Training completed!")
        print(f"Best model saved at: runs/detect/{self.project_name}_training/weights/best.pt")
        
        return results
    
    def validate_model(self, model_path):
        """Validate the trained model."""
        print("Validating trained model...")
        
        model = YOLO(model_path)
        
        # Run validation
        results = model.val(
            data=str(self.dataset_dir / "dataset.yaml"),
            plots=True
        )
        
        print("Validation completed!")
        return results
    
    def test_on_new_image(self, model_path, test_image_path):
        """Test the trained model on a new image."""
        print(f"Testing model on: {test_image_path}")
        
        model = YOLO(model_path)
        
        # Run inference
        results = model(test_image_path)
        
        # Save results
        for i, result in enumerate(results):
            result.save(f"test_result_{i}.jpg")
            print(f"Result saved: test_result_{i}.jpg")
        
        return results


def create_manual_annotation_guide():
    """Create a guide for manual annotation improvement."""
    guide = """
# Manual Annotation Improvement Guide

After running the automatic annotation, you should manually review and improve the annotations:

## Tools for Manual Annotation:
1. **LabelImg** (Recommended): https://github.com/heartexlabs/labelImg
2. **Roboflow**: https://roboflow.com/ (Web-based)
3. **CVAT**: https://cvat.org/ (Advanced)

## Installation of LabelImg:
```bash
pip install labelImg
labelImg
```

## Annotation Guidelines:

### Class Definitions:
- **question_text**: Main question content area
- **answer_area**: Where students write answers
- **multiple_choice**: A, B, C, D option areas
- **question_number**: Question numbering (1, 2, 3, etc.)
- **instruction_text**: Headers, instructions, section titles
- **diagram_area**: Figures, charts, diagrams
- **student_info**: Name, roll number, date fields

### Best Practices:
1. **Tight Bounding Boxes**: Draw boxes as tight as possible around text/content
2. **Consistent Labeling**: Use the same class for similar elements
3. **No Overlapping**: Avoid overlapping bounding boxes
4. **Include Context**: For answer areas, include the space where students write
5. **Quality over Quantity**: Better to have fewer high-quality annotations

### Annotation Process:
1. Open LabelImg and load your dataset directory
2. Review each auto-generated annotation
3. Adjust bounding boxes for better fit
4. Correct class labels if needed
5. Add missing annotations
6. Remove incorrect annotations
7. Save in YOLO format

## After Manual Annotation:
Run the training script to train your custom model!
"""
    
    with open("annotation_guide.md", "w") as f:
        f.write(guide)
    
    print("Manual annotation guide created: annotation_guide.md")


if __name__ == "__main__":
    print("=" * 60)
    print("YOLOv8 FINE-TUNING FOR QUESTION PAPER DETECTION")
    print("=" * 60)
    
    # Initialize fine-tuner
    fine_tuner = YOLOFineTuner("question_paper_detection")
    
    # Step 1: Create dataset config
    config_path = fine_tuner.create_dataset_config()
    
    # Step 2: Prepare your images (add your image paths here)
    image_paths = ["1.jpg", "2.jpg"]  # Add more images as needed
    fine_tuner.prepare_images_for_annotation(image_paths)
    
    # Step 3: Create automatic annotations as starting point
    fine_tuner.create_annotation_template()
    
    # Step 4: Create manual annotation guide
    create_manual_annotation_guide()
    
    print("\n" + "=" * 60)
    print("SETUP COMPLETED!")
    print("=" * 60)
    print("\nNext Steps:")
    print("1. Review the auto-generated annotations in annotated_*.jpg files")
    print("2. Install LabelImg: pip install labelImg")
    print("3. Run: labelImg")
    print("4. Open your dataset directory and improve annotations")
    print("5. Run training when annotations are ready")
    print("\nTo start training after annotation:")
    print("python yolo_finetuning_guide.py --train")
    
    # Optional: If you want to train immediately with current annotations
    import sys
    if "--train" in sys.argv:
        print("\nStarting training with current annotations...")
        fine_tuner.split_dataset()
        results = fine_tuner.train_model(epochs=50)  # Reduced epochs for testing
        print("Training completed! Check runs/detect/ for results.")