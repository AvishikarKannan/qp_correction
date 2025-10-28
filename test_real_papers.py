#!/usr/bin/env python3
"""
Test the pipeline with real question paper images
"""

from exam_correction_pipeline import ExamCorrectionPipeline
import json
import cv2
from pathlib import Path


def test_with_real_papers():
    """Test the pipeline with the actual question paper images."""
    print("=" * 60)
    print("TESTING WITH REAL QUESTION PAPERS")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = ExamCorrectionPipeline()
    
    # Test with both images
    for image_name in ["1.jpg", "2.jpg"]:
        if not Path(image_name).exists():
            print(f"Image {image_name} not found, skipping...")
            continue
        
        print(f"\n{'='*40}")
        print(f"TESTING WITH {image_name}")
        print(f"{'='*40}")
        
        # Create output directory for this image
        output_dir = f"test_output_{image_name.split('.')[0]}"
        
        # Step 1: Test layout detection only
        print("\n1. LAYOUT DETECTION TEST")
        print("-" * 30)
        detected_regions = pipeline.detect_layout(image_name, f"{output_dir}/regions")
        
        print(f"Detected {len(detected_regions)} regions:")
        for region in detected_regions:
            bbox = region['bbox']
            print(f"  {region['region_id']}: ({bbox[0]}, {bbox[1]}) -> ({bbox[2]}, {bbox[3]}) "
                  f"Size: {bbox[2]-bbox[0]}x{bbox[3]-bbox[1]}")
        
        # Step 2: Test text extraction
        print("\n2. TEXT EXTRACTION TEST")
        print("-" * 30)
        extracted_answers = pipeline.extract_text(detected_regions)
        
        print("Extracted text:")
        for q_id, text in extracted_answers.items():
            print(f"  {q_id}: '{text[:100]}{'...' if len(text) > 100 else ''}'")
        
        # Step 3: Create sample model answers for this image
        print("\n3. CREATING SAMPLE MODEL ANSWERS")
        print("-" * 30)
        
        # Create generic model answers based on number of detected regions
        model_answers = {}
        sample_answers = [
            "The answer involves mathematical calculation and proper formula application",
            "This question requires understanding of basic scientific principles",
            "The solution demonstrates knowledge of fundamental concepts",
            "This answer shows comprehension of the subject matter",
            "The response indicates proper analytical thinking",
            "This solution requires step-by-step problem solving",
            "The answer demonstrates theoretical understanding",
            "This response shows practical application of concepts",
            "The solution involves logical reasoning and analysis",
            "This answer requires synthesis of multiple concepts",
            "The response demonstrates critical thinking skills",
            "This solution shows understanding of core principles",
            "The answer involves proper methodology and approach",
            "This response requires detailed explanation and reasoning",
            "The solution demonstrates comprehensive knowledge"
        ]
        
        for i, region in enumerate(detected_regions):
            if i < len(sample_answers):
                model_answers[region['region_id']] = sample_answers[i]
            else:
                model_answers[region['region_id']] = f"Sample answer for {region['region_id']}"
        
        # Step 4: Test evaluation
        print("\n4. EVALUATION TEST")
        print("-" * 30)
        results = pipeline.evaluate_answers(extracted_answers, model_answers)
        
        # Step 5: Save results
        print("\n5. SAVING RESULTS")
        print("-" * 30)
        Path(output_dir).mkdir(exist_ok=True)
        
        json_path = f"{output_dir}/results.json"
        csv_path = f"{output_dir}/results.csv"
        
        pipeline.save_results(results, json_path, 'json')
        pipeline.save_results(results, csv_path, 'csv')
        
        # Print summary
        total_marks = sum(result['marks'] for result in results.values())
        max_marks = len(results) * 5
        percentage = (total_marks / max_marks) * 100 if max_marks > 0 else 0
        
        print(f"\nSUMMARY for {image_name}:")
        print(f"  Regions detected: {len(detected_regions)}")
        print(f"  Total marks: {total_marks}/{max_marks}")
        print(f"  Percentage: {percentage:.1f}%")
        print(f"  Results saved to: {output_dir}/")
        
        # Create visualization
        create_detection_visualization(image_name, detected_regions, output_dir)


def create_detection_visualization(image_path: str, regions: list, output_dir: str):
    """Create a visualization showing detected regions."""
    image = cv2.imread(image_path)
    if image is None:
        return
    
    # Draw detected regions
    for i, region in enumerate(regions):
        bbox = region['bbox']
        x1, y1, x2, y2 = bbox
        
        # Draw rectangle
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
        
        # Add label
        label = region['region_id']
        cv2.putText(image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.8, (0, 255, 0), 2)
        
        # Add region number
        cv2.putText(image, str(i+1), (x1+5, y1+25), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 255, 255), 2)
    
    # Save visualization
    Path(output_dir).mkdir(exist_ok=True)
    output_path = f"{output_dir}/detected_regions_visualization.jpg"
    cv2.imwrite(output_path, image)
    print(f"  Visualization saved to: {output_path}")


if __name__ == "__main__":
    test_with_real_papers()
    
    print("\n" + "=" * 60)
    print("TESTING COMPLETED!")
    print("Check the test_output_* directories for detailed results")
    print("=" * 60)