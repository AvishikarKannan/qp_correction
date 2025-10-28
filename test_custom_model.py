#!/usr/bin/env python3
"""
Test the custom trained YOLO model
"""

from ultralytics import YOLO
from pathlib import Path
from exam_correction_pipeline import ExamCorrectionPipeline


def test_custom_model():
    """Test the custom trained model."""
    
    model_path = "runs/detect/question_paper_model/weights/best.pt"
    
    if not Path(model_path).exists():
        print("❌ Custom model not found. Run train_custom_yolo.py first.")
        return
    
    print("🧪 Testing Custom YOLO Model")
    print("=" * 50)
    
    # Test with lower confidence threshold
    model = YOLO(model_path)
    
    for img_name in ["1.jpg", "2.jpg"]:
        if Path(img_name).exists():
            print(f"\n📸 Testing on {img_name}...")
            
            # Try different confidence thresholds
            for conf in [0.1, 0.05, 0.01]:
                print(f"  Confidence threshold: {conf}")
                results = model(img_name, conf=conf)
                
                if results[0].boxes is not None and len(results[0].boxes) > 0:
                    print(f"  ✅ Detected {len(results[0].boxes)} regions")
                    
                    # Save result
                    output_path = f"custom_model_result_{img_name.split('.')[0]}_conf{conf}.jpg"
                    results[0].save(output_path)
                    print(f"  💾 Saved: {output_path}")
                    break
                else:
                    print(f"  ❌ No detections at confidence {conf}")
    
    # Test integration with main pipeline
    print(f"\n🔗 Testing integration with main pipeline...")
    
    try:
        pipeline = ExamCorrectionPipeline(yolo_model_path=model_path)
        
        # Test on one image
        results = pipeline.detect_layout("1.jpg", "custom_test_output")
        print(f"✅ Pipeline integration successful!")
        print(f"   Detected {len(results)} regions using custom model + fallback")
        
    except Exception as e:
        print(f"❌ Pipeline integration failed: {e}")


def analyze_training_results():
    """Analyze the training results."""
    
    results_dir = Path("runs/detect/question_paper_model")
    
    if not results_dir.exists():
        print("❌ Training results not found")
        return
    
    print("\n📊 Training Analysis")
    print("=" * 30)
    
    # Check if training plots exist
    plots = list(results_dir.glob("*.png"))
    if plots:
        print(f"📈 Training plots available:")
        for plot in plots:
            print(f"   - {plot.name}")
    
    # Check model files
    weights_dir = results_dir / "weights"
    if weights_dir.exists():
        models = list(weights_dir.glob("*.pt"))
        print(f"\n🤖 Model files:")
        for model in models:
            size_mb = model.stat().st_size / (1024 * 1024)
            print(f"   - {model.name} ({size_mb:.1f} MB)")
    
    # Training metrics (if available)
    results_file = results_dir / "results.csv"
    if results_file.exists():
        print(f"\n📋 Training completed successfully")
        print(f"   Results saved in: {results_file}")
    
    print(f"\n💡 Next Steps:")
    print(f"   1. Review training plots in {results_dir}")
    print(f"   2. If detection is poor, try:")
    print(f"      - Adding more training images")
    print(f"      - Improving annotation quality")
    print(f"      - Training for more epochs")
    print(f"   3. Use the model in your pipeline:")
    print(f"      pipeline = ExamCorrectionPipeline(yolo_model_path='{weights_dir}/best.pt')")


if __name__ == "__main__":
    test_custom_model()
    analyze_training_results()