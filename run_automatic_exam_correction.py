#!/usr/bin/env python3
"""
Run the Fully Automatic Exam Correction System
"""

from fully_automatic_exam_pipeline import FullyAutomaticExamPipeline
from pathlib import Path
import json


def main():
    """Run the automatic exam correction system."""
    
    print("🚀 STARTING FULLY AUTOMATIC EXAM CORRECTION")
    print("=" * 60)
    
    # Check if images exist
    images_to_process = []
    for img in ["1.jpg", "2.jpg"]:
        if Path(img).exists():
            images_to_process.append(img)
            print(f"✅ Found: {img}")
        else:
            print(f"❌ Missing: {img}")
    
    if not images_to_process:
        print("\n❌ No images found to process!")
        print("Make sure 1.jpg and/or 2.jpg are in the current directory")
        return
    
    # Set up answer key
    answer_key = {
        1: 'C',  # Lollipop subtraction: 6-4=2
        2: 'A',  # Raj & Diya candles: 0+4=4 (assuming A is 4)
        3: 'B',  # Additional questions
        4: 'A',
        5: 'C'
    }
    
    print(f"\n📋 Answer Key:")
    for q_num, answer in answer_key.items():
        print(f"   Question {q_num}: {answer}")
    
    # Initialize the pipeline
    print(f"\n🔧 Initializing Pipeline...")
    try:
        pipeline = FullyAutomaticExamPipeline()
        print("✅ Pipeline initialized successfully")
    except Exception as e:
        print(f"❌ Error initializing pipeline: {e}")
        return
    
    # Process each image
    all_results = {}
    
    for image_path in images_to_process:
        print(f"\n" + "="*50)
        print(f"📸 PROCESSING: {image_path}")
        print("="*50)
        
        try:
            # Run the fully automatic processing
            results = pipeline.process_exam_fully_automatic(
                image_path=image_path,
                answer_key=answer_key,
                output_dir=f"automatic_results_{Path(image_path).stem}"
            )
            
            all_results[image_path] = results
            
            # Display summary
            print(f"\n🎉 PROCESSING COMPLETE FOR {image_path}")
            print("-" * 40)
            
            perf = results['performance_summary']
            print(f"📊 PERFORMANCE SUMMARY:")
            print(f"   Total Score: {perf['total_marks']}/{perf['max_possible_marks']}")
            print(f"   Percentage: {perf['percentage']:.1f}%")
            print(f"   Questions Found: {results['exam_info']['questions_identified']}")
            print(f"   Regions Detected: {results['exam_info']['total_regions_detected']}")
            
            print(f"\n📝 QUESTION RESULTS:")
            for result in results['question_details']:
                status = "✅" if result['marks_awarded'] == 5 else "⚡" if result['marks_awarded'] > 0 else "❌"
                print(f"   {status} Q{result['question_number']}: {result['marks_awarded']}/5 marks")
                print(f"      Student: '{result['student_answer']}' | Correct: '{result['correct_answer']}'")
            
        except Exception as e:
            print(f"❌ Error processing {image_path}: {e}")
            import traceback
            traceback.print_exc()
    
    # Overall summary
    if all_results:
        print(f"\n" + "="*60)
        print(f"🏆 OVERALL SUMMARY")
        print("="*60)
        
        total_marks_all = 0
        max_marks_all = 0
        
        for image_path, results in all_results.items():
            perf = results['performance_summary']
            total_marks_all += perf['total_marks']
            max_marks_all += perf['max_possible_marks']
            
            print(f"\n📄 {image_path}:")
            print(f"   Score: {perf['total_marks']}/{perf['max_possible_marks']} ({perf['percentage']:.1f}%)")
        
        overall_percentage = (total_marks_all / max_marks_all * 100) if max_marks_all > 0 else 0
        print(f"\n🎯 COMBINED RESULTS:")
        print(f"   Total Score: {total_marks_all}/{max_marks_all}")
        print(f"   Overall Percentage: {overall_percentage:.1f}%")
        
        print(f"\n📁 Results saved in:")
        for image_path in all_results.keys():
            output_dir = f"automatic_results_{Path(image_path).stem}"
            print(f"   - {output_dir}/")
    
    print(f"\n🎉 AUTOMATIC EXAM CORRECTION COMPLETED!")


if __name__ == "__main__":
    main()