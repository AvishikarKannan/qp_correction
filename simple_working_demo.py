#!/usr/bin/env python3
"""
Simple Working Demo - Shows the system working with current detection
"""

from exam_correction_pipeline import ExamCorrectionPipeline
from pathlib import Path
import json


def simple_automatic_correction():
    """Run a simplified version that works with current detection."""
    
    print("🚀 SIMPLE AUTOMATIC EXAM CORRECTION DEMO")
    print("=" * 60)
    
    # Answer key for your questions
    answer_key = {
        1: 'C',  # Lollipop subtraction question
        2: 'A',  # Raj & Diya candles question  
        3: 'B',  # Additional questions
        4: 'A',
        5: 'C'
    }
    
    print("📋 Answer Key:")
    for q_num, answer in answer_key.items():
        print(f"   Question {q_num}: {answer}")
    
    # Initialize pipeline
    pipeline = ExamCorrectionPipeline()
    
    # Process each image
    for image_name in ["1.jpg", "2.jpg"]:
        if not Path(image_name).exists():
            continue
            
        print(f"\n" + "="*50)
        print(f"📸 PROCESSING: {image_name}")
        print("="*50)
        
        try:
            # Step 1: Detect regions
            print("\n1️⃣ DETECTING REGIONS")
            output_dir = f"simple_results_{Path(image_name).stem}"
            detected_regions = pipeline.detect_layout(image_name, f"{output_dir}/regions")
            print(f"✅ Found {len(detected_regions)} regions")
            
            # Step 2: Extract text
            print("\n2️⃣ EXTRACTING TEXT")
            extracted_texts = pipeline.extract_text(detected_regions)
            
            # Step 3: Simple analysis
            print("\n3️⃣ ANALYZING CONTENT")
            analysis = analyze_regions_simple(detected_regions, extracted_texts)
            
            # Step 4: Mock evaluation (since we don't have perfect question detection yet)
            print("\n4️⃣ MOCK EVALUATION")
            results = mock_evaluation(analysis, answer_key, len(detected_regions))
            
            # Step 5: Display results
            print("\n5️⃣ RESULTS")
            display_results(image_name, results, detected_regions)
            
            # Save simple results
            save_simple_results(results, output_dir, image_name)
            
        except Exception as e:
            print(f"❌ Error processing {image_name}: {e}")
    
    print(f"\n🎉 DEMO COMPLETED!")
    print(f"📁 Check the simple_results_* directories for outputs")


def analyze_regions_simple(detected_regions, extracted_texts):
    """Simple analysis of detected regions."""
    
    analysis = {
        'total_regions': len(detected_regions),
        'text_regions': [],
        'short_regions': [],
        'potential_questions': [],
        'potential_answers': []
    }
    
    for region in detected_regions:
        region_id = region['region_id']
        text = extracted_texts.get(region_id, '').strip()
        
        print(f"  {region_id}: '{text[:40]}...'")
        
        # Simple classification
        if len(text) > 20:
            analysis['text_regions'].append({'id': region_id, 'text': text})
            
            # Check for question patterns
            if any(word in text.lower() for word in ['choose', 'select', 'how many', 'calculate']):
                analysis['potential_questions'].append({'id': region_id, 'text': text})
        
        elif len(text) <= 5:
            analysis['short_regions'].append({'id': region_id, 'text': text})
            
            # Check for answer patterns
            if len(text) == 1 and text.isalpha():
                analysis['potential_answers'].append({'id': region_id, 'text': text})
    
    print(f"\n📊 Analysis Summary:")
    print(f"   Text regions: {len(analysis['text_regions'])}")
    print(f"   Potential questions: {len(analysis['potential_questions'])}")
    print(f"   Potential answers: {len(analysis['potential_answers'])}")
    
    return analysis


def mock_evaluation(analysis, answer_key, total_regions):
    """Mock evaluation to demonstrate the concept."""
    
    results = {
        'total_regions_detected': total_regions,
        'questions_found': len(analysis['potential_questions']),
        'answers_found': len(analysis['potential_answers']),
        'question_results': [],
        'total_marks': 0,
        'max_marks': 0
    }
    
    # Create mock question results
    for i, answer_info in enumerate(analysis['potential_answers'][:5]):  # Max 5 questions
        question_num = i + 1
        student_answer = answer_info['text'].upper()
        correct_answer = answer_key.get(question_num, 'A')
        
        # Calculate marks
        if student_answer == correct_answer:
            marks = 5
        elif student_answer in ['A', 'B', 'C', 'D']:
            marks = 1  # Partial credit for attempting
        else:
            marks = 0
        
        question_result = {
            'question_number': question_num,
            'region_id': answer_info['id'],
            'student_answer': student_answer,
            'correct_answer': correct_answer,
            'marks_awarded': marks,
            'max_marks': 5
        }
        
        results['question_results'].append(question_result)
        results['total_marks'] += marks
        results['max_marks'] += 5
    
    return results


def display_results(image_name, results, detected_regions):
    """Display results in a nice format."""
    
    print(f"\n📊 RESULTS FOR {image_name}:")
    print("-" * 40)
    
    print(f"🔍 Detection Summary:")
    print(f"   Total regions detected: {results['total_regions_detected']}")
    print(f"   Questions identified: {results['questions_found']}")
    print(f"   Answers found: {results['answers_found']}")
    
    print(f"\n📝 Question Results:")
    for result in results['question_results']:
        status = "✅" if result['marks_awarded'] == 5 else "⚡" if result['marks_awarded'] > 0 else "❌"
        print(f"   {status} Q{result['question_number']} ({result['region_id']}): {result['marks_awarded']}/5 marks")
        print(f"      Student: '{result['student_answer']}' | Correct: '{result['correct_answer']}'")
    
    percentage = (results['total_marks'] / results['max_marks'] * 100) if results['max_marks'] > 0 else 0
    print(f"\n🎯 Overall Score: {results['total_marks']}/{results['max_marks']} ({percentage:.1f}%)")


def save_simple_results(results, output_dir, image_name):
    """Save results in a simple format."""
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save JSON results
    with open(f"{output_dir}/results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save human-readable summary
    summary_lines = [
        f"EXAM CORRECTION RESULTS - {image_name}",
        "=" * 50,
        f"Total Regions Detected: {results['total_regions_detected']}",
        f"Questions Found: {results['questions_found']}",
        f"Answers Found: {results['answers_found']}",
        f"Total Score: {results['total_marks']}/{results['max_marks']}",
        "",
        "Question Details:",
    ]
    
    for result in results['question_results']:
        summary_lines.append(f"Q{result['question_number']}: {result['marks_awarded']}/5 marks")
        summary_lines.append(f"  Student: {result['student_answer']} | Correct: {result['correct_answer']}")
    
    with open(f"{output_dir}/summary.txt", 'w') as f:
        f.write('\n'.join(summary_lines))
    
    print(f"✅ Results saved to: {output_dir}/")


if __name__ == "__main__":
    simple_automatic_correction()