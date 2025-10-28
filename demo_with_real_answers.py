#!/usr/bin/env python3
"""
Demo script showing the pipeline with realistic extracted answers
"""

from exam_correction_pipeline import ExamCorrectionPipeline
import json


def demo_with_realistic_answers():
    """Demonstrate the pipeline with realistic extracted answers."""
    print("=" * 60)
    print("DEMO: REALISTIC ANSWER EVALUATION")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = ExamCorrectionPipeline()
    
    # Simulate realistic extracted answers (what OCR might extract)
    extracted_answers = {
        'Q1': 'Paris is capital of France',  # Close match
        'Q2': 'Plants use sunlight to make food',  # Partial match
        'Q3': 'H2O',  # Short but correct
        'Q4': 'Shakespeare wrote Romeo and Juliet',  # Good match
        'Q5': 'Speed of light is 3x10^8 m/s',  # Different format but correct
        'Q6': 'DNA is genetic material'  # Simplified but correct
    }
    
    # Model answers
    model_answers = {
        'Q1': 'Paris is the capital city of France',
        'Q2': 'Photosynthesis is the process by which plants convert sunlight into energy',
        'Q3': 'Water has the chemical formula H2O',
        'Q4': 'William Shakespeare wrote the play Romeo and Juliet',
        'Q5': 'The speed of light in vacuum is approximately 299,792,458 meters per second',
        'Q6': 'DNA stands for Deoxyribonucleic acid, the molecule that carries genetic information'
    }
    
    print("\nEXTRACTED ANSWERS:")
    print("-" * 30)
    for q_id, answer in extracted_answers.items():
        print(f"{q_id}: {answer}")
    
    print("\nMODEL ANSWERS:")
    print("-" * 30)
    for q_id, answer in model_answers.items():
        print(f"{q_id}: {answer}")
    
    # Evaluate answers
    print("\nEVALUATION RESULTS:")
    print("-" * 30)
    results = pipeline.evaluate_answers(extracted_answers, model_answers)
    
    total_marks = 0
    for q_id, result in results.items():
        similarity = result['similarity']
        marks = result['marks']
        total_marks += marks
        
        print(f"{q_id}: Similarity = {similarity:.3f}, Marks = {marks}/5")
        print(f"    Extracted: '{result['predicted_answer']}'")
        print(f"    Expected:  '{result['model_answer'][:50]}...'")
        print()
    
    print("=" * 60)
    print(f"TOTAL SCORE: {total_marks}/30 ({(total_marks/30)*100:.1f}%)")
    print("=" * 60)
    
    # Test with different thresholds
    print("\nTESTING DIFFERENT THRESHOLDS:")
    print("-" * 40)
    
    # Lenient thresholds
    lenient_thresholds = {
        'full_marks': 0.70,
        'partial_marks': 0.50,
        'low_marks': 0.30
    }
    
    lenient_results = pipeline.evaluate_answers(extracted_answers, model_answers, lenient_thresholds)
    lenient_total = sum(result['marks'] for result in lenient_results.values())
    
    print(f"Lenient thresholds (0.70/0.50/0.30): {lenient_total}/30 ({(lenient_total/30)*100:.1f}%)")
    
    # Strict thresholds
    strict_thresholds = {
        'full_marks': 0.95,
        'partial_marks': 0.80,
        'low_marks': 0.60
    }
    
    strict_results = pipeline.evaluate_answers(extracted_answers, model_answers, strict_thresholds)
    strict_total = sum(result['marks'] for result in strict_results.values())
    
    print(f"Strict thresholds (0.95/0.80/0.60):   {strict_total}/30 ({(strict_total/30)*100:.1f}%)")
    
    # Save results
    pipeline.save_results(results, "demo_results.json", "json")
    print(f"\n✓ Results saved to demo_results.json")


if __name__ == "__main__":
    demo_with_realistic_answers()