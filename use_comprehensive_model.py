#!/usr/bin/env python3
"""
Use the comprehensive YOLO model in the exam correction pipeline
"""

from exam_correction_pipeline import ExamCorrectionPipeline
import json

def test_comprehensive_model():
    """Test the comprehensive model with the exam correction pipeline."""
    
    print("🚀 TESTING COMPREHENSIVE MODEL IN PIPELINE")
    print("=" * 60)
    
    # Initialize pipeline with the comprehensive model
    model_path = "runs/detect/comprehensive_question_detector/weights/best.pt"
    pipeline = ExamCorrectionPipeline(yolo_model_path=model_path)
    
    # Set low confidence threshold for detection
    pipeline.yolo_confidence = 0.01  # Very low confidence to catch all regions
    
    # Test on both images
    results = {}
    
    for img in ["1.jpg", "2.jpg"]:
        print(f"\n📸 Processing {img}:")
        print("-" * 30)
        
        # Detect regions with comprehensive model
        output_dir = f"comprehensive_pipeline_test_{img.split('.')[0]}"
        regions = pipeline.detect_layout(img, output_dir)
        print(f"   ✅ Detected {len(regions)} regions")
        
        # Extract text from detected regions
        texts = pipeline.extract_text(regions)
        print(f"   📝 Extracted text from {len(texts)} regions")
        
        # Show sample results
        sample_texts = {}
        for i, (region_id, text) in enumerate(list(texts.items())[:5]):
            clean_text = text.strip()
            if clean_text:
                sample_texts[region_id] = clean_text
                print(f"   {region_id}: '{clean_text[:60]}{'...' if len(clean_text) > 60 else ''}'")
        
        # Store results
        results[img] = {
            "regions_detected": len(regions),
            "texts_extracted": len(texts),
            "sample_texts": sample_texts,
            "output_directory": output_dir
        }
    
    # Save comprehensive results
    with open("comprehensive_pipeline_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n" + "=" * 60)
    print(f"🎉 COMPREHENSIVE PIPELINE TEST COMPLETED!")
    print("=" * 60)
    
    print(f"\n📊 SUMMARY:")
    for img, result in results.items():
        print(f"   {img}:")
        print(f"     - Regions detected: {result['regions_detected']}")
        print(f"     - Texts extracted: {result['texts_extracted']}")
        print(f"     - Output directory: {result['output_directory']}")
    
    print(f"\n📁 FILES CREATED:")
    print(f"   - comprehensive_pipeline_results.json (detailed results)")
    print(f"   - comprehensive_pipeline_test_* directories (detection outputs)")
    
    print(f"\n🚀 NEXT STEPS:")
    print(f"   1. Check the output directories for visual results")
    print(f"   2. Review comprehensive_pipeline_results.json for text extraction")
    print(f"   3. Use this model in your main pipeline!")
    
    return results


def create_pipeline_config():
    """Create a configuration script for using the comprehensive model."""
    
    config_script = '''#!/usr/bin/env python3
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
    
    print(f"📸 Processing: {image_path}")
    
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
'''
    
    with open("comprehensive_pipeline_config.py", 'w') as f:
        f.write(config_script)
    
    print("✅ Created comprehensive_pipeline_config.py")


if __name__ == "__main__":
    # Test the comprehensive model
    results = test_comprehensive_model()
    
    # Create configuration script
    create_pipeline_config()
    
    print(f"\n🎯 The comprehensive model is ready to use!")
    print(f"   Model path: runs/detect/comprehensive_question_detector/weights/best.pt")
    print(f"   Confidence threshold: 0.01")
    print(f"   Configuration script: comprehensive_pipeline_config.py")