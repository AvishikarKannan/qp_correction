#!/usr/bin/env python3
"""
Cleanup old training data and retrain YOLO model with correct markings
"""

import shutil
import os
from pathlib import Path
from ultralytics import YOLO
import yaml


def cleanup_old_files():
    """Remove old training data and temporary files."""
    
    print("🧹 CLEANING UP OLD FILES")
    print("=" * 40)
    
    # Directories to remove
    cleanup_dirs = [
        "datasets",
        "runs/detect",
        "yolo_dataset", 
        "automatic_results_1",
        "automatic_results_2",
        "simple_results_1", 
        "simple_results_2",
        "comparison_output_1",
        "comparison_output_2",
        "test_output_1",
        "test_output_2",
        "final_results_1",
        "final_results_2",
        "correction_output",
        "improved_output_1",
        "improved_output_2"
    ]
    
    # Files to remove
    cleanup_files = [
        "temp_detection_image.jpg",
        "analyzed_1.jpg",
        "analyzed_2.jpg", 
        "text_regions_1.jpg",
        "text_regions_2.jpg",
        "comparison_1.jpg",
        "comparison_2.jpg",
        "yolo_detection_1.jpg",
        "yolo_detection_2.jpg",
        "custom_yolo_result_1.jpg",
        "custom_yolo_result_2.jpg",
        "low_confidence_detection_1.jpg",
        "low_confidence_detection_2.jpg",
        "yolo_clean_detection_1.jpg",
        "yolo_clean_detection_2.jpg",
        "yolo_builtin_result_1.jpg",
        "yolo_builtin_result_2.jpg",
        "custom_model_result_1.jpg",
        "custom_model_result_2.jpg",
        "trained_model_result_1.jpg",
        "trained_model_result_2.jpg",
        "demo_results.json",
        "model_answers.json",
        "model_answers_1.json",
        "model_answers_2.json",
        "sample_exam_paper.jpg",
        "step1_original.jpg",
        "step1_grayscale.jpg",
        "step2_morphological_gradient.jpg",
        "step3_threshold.jpg",
        "step4_morphological_close.jpg",
        "step5a_all_contours.jpg",
        "recreated_text_regions_1.jpg",
        "test_results.json",
        "test_results.csv"
    ]
    
    # Remove directories
    for dir_name in cleanup_dirs:
        if Path(dir_name).exists():
            try:
                shutil.rmtree(dir_name)
                print(f"✅ Removed directory: {dir_name}")
            except Exception as e:
                print(f"❌ Could not remove {dir_name}: {e}")
    
    # Remove files
    for file_name in cleanup_files:
        if Path(file_name).exists():
            try:
                os.remove(file_name)
                print(f"✅ Removed file: {file_name}")
            except Exception as e:
                print(f"❌ Could not remove {file_name}: {e}")
    
    print(f"\n🎉 Cleanup completed!")


def verify_marked_images():
    """Verify that the correctly marked images exist."""
    
    print("\n🔍 VERIFYING MARKED IMAGES")
    print("=" * 40)
    
    required_files = {
        "1.jpg": "Original exam paper 1",
        "2.jpg": "Original exam paper 2", 
        "1_marked.jpg": "Marked version of 1.jpg with green boxes",
        "2_marked.jpg": "Marked version of 2.jpg with green boxes"
    }
    
    all_present = True
    
    for file_name, description in required_files.items():
        if Path(file_name).exists():
            print(f"✅ Found: {file_name} - {description}")
        else:
            print(f"❌ Missing: {file_name} - {description}")
            all_present = False
    
    if not all_present:
        print(f"\n⚠️  Please ensure all required files are present before retraining!")
        return False
    
    print(f"\n✅ All required files present!")
    return True


def retrain_yolo_model():
    """Retrain YOLO model with correct markings."""
    
    print("\n🚀 RETRAINING YOLO MODEL")
    print("=" * 40)
    
    try:
        # Import the extraction system
        from extract_annotations_from_marked_images import GreenBoxAnnotationExtractor
        
        # Initialize extractor
        extractor = GreenBoxAnnotationExtractor()
        
        # Set up the correct mapping
        marked_images = {
            "1.jpg": "1_marked.jpg",  # Correct mapping now
            "2.jpg": "2_marked.jpg"   # Correct mapping now
        }
        
        original_images = {
            "1.jpg": "1.jpg",
            "2.jpg": "2.jpg"
        }
        
        print("📋 Correct Image Mapping:")
        for orig, marked in marked_images.items():
            print(f"   {orig} → {marked}")
        
        # Create training dataset with correct mappings
        print(f"\n📦 Creating Training Dataset...")
        dataset_dir = extractor.create_training_dataset(
            marked_images, 
            original_images,
            "corrected_question_detection"
        )
        
        # Train the model
        print(f"\n🏋️ Training YOLO Model...")
        model_path = extractor.train_model_from_annotations(
            dataset_dir,
            epochs=100,  # More epochs for better training
            model_size="yolov8n.pt"
        )
        
        print(f"\n🎉 Training completed!")
        print(f"📁 New model saved at: {model_path}")
        
        # Test the new model
        print(f"\n🧪 Testing New Model...")
        extractor.test_trained_model(model_path, ["1.jpg", "2.jpg"])
        
        return model_path
        
    except Exception as e:
        print(f"❌ Error during retraining: {e}")
        import traceback
        traceback.print_exc()
        return None


def update_pipeline_config(model_path):
    """Update pipeline to use the new model."""
    
    if not model_path or not Path(model_path).exists():
        print("❌ No valid model path provided")
        return
    
    print(f"\n🔧 UPDATING PIPELINE CONFIGURATION")
    print("=" * 40)
    
    # Create a simple script to use the new model
    config_script = f'''#!/usr/bin/env python3
"""
Use the retrained YOLO model in the exam correction pipeline
"""

from exam_correction_pipeline import ExamCorrectionPipeline

# Initialize pipeline with retrained model
pipeline = ExamCorrectionPipeline(yolo_model_path="{model_path}")

# Test on your images
print("🧪 Testing retrained model...")

for img in ["1.jpg", "2.jpg"]:
    print(f"\\n📸 Testing {{img}}:")
    
    # Detect regions with new model
    regions = pipeline.detect_layout(img, f"retrained_test_{{img.split('.')[0]}}")
    print(f"   Detected {{len(regions)}} regions")
    
    # Extract text
    texts = pipeline.extract_text(regions)
    
    # Show some results
    for i, (region_id, text) in enumerate(list(texts.items())[:5]):
        print(f"   {{region_id}}: '{{text[:40]}}...'")

print("\\n✅ Retrained model test completed!")
print("📁 Check retrained_test_* directories for results")
'''
    
    with open("use_retrained_model.py", 'w') as f:
        f.write(config_script)
    
    print(f"✅ Created use_retrained_model.py")
    print(f"📝 Run: python use_retrained_model.py to test the new model")


def main():
    """Main cleanup and retraining process."""
    
    print("🔄 YOLO MODEL CLEANUP AND RETRAINING")
    print("=" * 60)
    
    # Step 1: Cleanup old files
    cleanup_old_files()
    
    # Step 2: Verify marked images
    if not verify_marked_images():
        return
    
    # Step 3: Retrain model
    model_path = retrain_yolo_model()
    
    # Step 4: Update configuration
    update_pipeline_config(model_path)
    
    print(f"\n" + "=" * 60)
    print(f"🎉 CLEANUP AND RETRAINING COMPLETED!")
    print("=" * 60)
    
    if model_path:
        print(f"\n✅ SUCCESS:")
        print(f"   🧹 Old files cleaned up")
        print(f"   🤖 New model trained with correct markings")
        print(f"   📁 Model saved: {model_path}")
        print(f"   🧪 Test script created: use_retrained_model.py")
        
        print(f"\n🚀 NEXT STEPS:")
        print(f"   1. Run: python use_retrained_model.py")
        print(f"   2. Check the detection results")
        print(f"   3. If good, use the new model in your pipeline!")
    else:
        print(f"\n❌ RETRAINING FAILED")
        print(f"   Please check the error messages above")


if __name__ == "__main__":
    main()