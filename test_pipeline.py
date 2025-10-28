#!/usr/bin/env python3
"""
Test script for the Exam Correction Pipeline
"""

import os
import json
from exam_correction_pipeline import ExamCorrectionPipeline, create_sample_data


def test_individual_components():
    """Test each component of the pipeline individually."""
    print("Testing individual pipeline components...")
    
    # Create sample data
    create_sample_data()
    
    # Initialize pipeline
    pipeline = ExamCorrectionPipeline()
    
    # Test 1: Layout Detection
    print("\n1. Testing Layout Detection...")
    detected_regions = pipeline.detect_layout("sample_exam_paper.jpg", "test_regions")
    print(f"Detected {len(detected_regions)} regions")
    
    # Test 2: Text Extraction
    print("\n2. Testing Text Extraction...")
    extracted_answers = pipeline.extract_text(detected_regions)
    print("Extracted answers:")
    for q_id, answer in extracted_answers.items():
        print(f"  {q_id}: {answer[:50]}...")
    
    # Test 3: Load Model Answers
    print("\n3. Testing Model Answer Loading...")
    model_answers = pipeline._load_model_answers("model_answers.json")
    print(f"Loaded {len(model_answers)} model answers")
    
    # Test 4: Answer Evaluation
    print("\n4. Testing Answer Evaluation...")
    results = pipeline.evaluate_answers(extracted_answers, model_answers)
    
    print("Evaluation results:")
    for q_id, result in results.items():
        print(f"  {q_id}: Similarity={result['similarity']}, Marks={result['marks']}")
    
    # Test 5: Save Results
    print("\n5. Testing Result Saving...")
    pipeline.save_results(results, "test_results.json", "json")
    pipeline.save_results(results, "test_results.csv", "csv")
    print("Results saved successfully")
    
    return results


def test_full_pipeline():
    """Test the complete pipeline end-to-end."""
    print("\n" + "="*60)
    print("TESTING COMPLETE PIPELINE")
    print("="*60)
    
    # Initialize pipeline
    pipeline = ExamCorrectionPipeline()
    
    # Run complete pipeline
    results = pipeline.run_pipeline(
        image_path="sample_exam_paper.jpg",
        model_answers_path="model_answers.json",
        output_dir="test_output"
    )
    
    return results


def test_custom_thresholds():
    """Test pipeline with custom similarity thresholds."""
    print("\n" + "="*60)
    print("TESTING CUSTOM THRESHOLDS")
    print("="*60)
    
    pipeline = ExamCorrectionPipeline()
    
    # Create mock data
    extracted_answers = {
        'Q1': 'Paris is the capital of France',
        'Q2': 'Plants make food using sunlight',
        'Q3': 'H2O is water'
    }
    
    model_answers = {
        'Q1': 'Paris is the capital city of France',
        'Q2': 'Photosynthesis is the process by which plants convert sunlight into energy',
        'Q3': 'Water has the chemical formula H2O'
    }
    
    # Test with strict thresholds
    strict_thresholds = {
        'full_marks': 0.95,
        'partial_marks': 0.80,
        'low_marks': 0.60
    }
    
    print("Testing with strict thresholds...")
    results_strict = pipeline.evaluate_answers(extracted_answers, model_answers, strict_thresholds)
    
    # Test with lenient thresholds
    lenient_thresholds = {
        'full_marks': 0.70,
        'partial_marks': 0.50,
        'low_marks': 0.30
    }
    
    print("Testing with lenient thresholds...")
    results_lenient = pipeline.evaluate_answers(extracted_answers, model_answers, lenient_thresholds)
    
    print("\nComparison:")
    for q_id in extracted_answers:
        strict_marks = results_strict[q_id]['marks']
        lenient_marks = results_lenient[q_id]['marks']
        similarity = results_strict[q_id]['similarity']
        print(f"{q_id}: Similarity={similarity:.3f}, Strict={strict_marks}, Lenient={lenient_marks}")


if __name__ == "__main__":
    try:
        # Test individual components
        test_individual_components()
        
        # Test full pipeline
        test_full_pipeline()
        
        # Test custom thresholds
        test_custom_thresholds()
        
        print("\n" + "="*60)
        print("ALL TESTS COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        # Cleanup test files
        cleanup_files = [
            "test_results.json", "test_results.csv",
            "sample_exam_paper.jpg", "model_answers.json"
        ]
        
        print("\nCleaning up test files...")
        for file in cleanup_files:
            if os.path.exists(file):
                os.remove(file)
                print(f"Removed {file}")
        
        # Remove test directories
        import shutil
        test_dirs = ["test_regions", "test_output"]
        for dir_name in test_dirs:
            if os.path.exists(dir_name):
                shutil.rmtree(dir_name)
                print(f"Removed directory {dir_name}")
        
        print("✓ Cleanup completed")
        
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()