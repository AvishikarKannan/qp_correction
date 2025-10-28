#!/usr/bin/env python3
"""
Use the retrained YOLO model in the exam correction pipeline
"""

from exam_correction_pipeline import ExamCorrectionPipeline

# Initialize pipeline with retrained model
pipeline = ExamCorrectionPipeline(yolo_model_path="runs/detect/custom_question_detector/weights/best.pt")

# Test on your images
print("🧪 Testing retrained model...")

for img in ["1.jpg", "2.jpg"]:
    print(f"\n📸 Testing {img}:")
    
    # Detect regions with new model
    regions = pipeline.detect_layout(img, f"retrained_test_{img.split('.')[0]}")
    print(f"   Detected {len(regions)} regions")
    
    # Extract text
    texts = pipeline.extract_text(regions)
    
    # Show some results
    for i, (region_id, text) in enumerate(list(texts.items())[:5]):
        print(f"   {region_id}: '{text[:40]}...'")

print("\n✅ Retrained model test completed!")
print("📁 Check retrained_test_* directories for results")