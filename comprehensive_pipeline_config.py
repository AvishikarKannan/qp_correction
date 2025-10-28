#!/usr/bin/env python3
"""
Configuration for using the comprehensive YOLO model
"""

from exam_correction_pipeline import ExamCorrectionPipeline

# Model configuration
COMPREHENSIVE_MODEL_PATH = "runs/detect/comprehensive_question_detector/weights/best.pt"
YOLO_CONFIDENCE = 0.01  # Low confidence to catch all regions
YOLO_IOU_THRESHOLD = 0.3

def create_comprehensive_pipeline():
    """Create a pipeline instance with the comprehensive model."""
    
    pipeline = ExamCorrectionPipeline(yolo_model_path=COMPREHENSIVE_MODEL_PATH)
    pipeline.yolo_confidence = YOLO_CONFIDENCE
    pipeline.yolo_iou_threshold = YOLO_IOU_THRESHOLD
    
    return pipeline

def process_exam_paper(image_path, output_dir=None):
    """Process a single exam paper with the comprehensive model."""
    
    if output_dir is None:
        output_dir = f"results_{image_path.split('.')[0]}"
    
    # Create pipeline
    pipeline = create_comprehensive_pipeline()
    
    print(f"Processing: {image_path}")
    
    # Detect regions
    regions = pipeline.detect_layout(image_path, output_dir)
    print(f"   Detected {len(regions)} regions")
    
    # Extract text
    texts = pipeline.extract_text(regions)
    print(f"   Extracted text from {len(texts)} regions")
    
    return regions, texts

# Example usage:
if __name__ == "__main__":
    # Process your exam papers
    for img in ["1.jpg", "2.jpg"]:
        regions, texts = process_exam_paper(img)
        
        # Show some results
        for region_id, text in list(texts.items())[:3]:
            print(f"   {region_id}: {text[:50]}...")