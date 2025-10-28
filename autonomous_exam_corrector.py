#!/usr/bin/env python3
"""
Autonomous Exam Corrector using Gemini 2.0 Flash API
Handles all question types automatically without requiring answer keys
"""

import os
import json
import csv
from pathlib import Path
import google.generativeai as genai
from PIL import Image

class AutonomousExamCorrector:
    def __init__(self):
        """Initialize Gemini API client for autonomous correction."""
        
        # Get API key from environment
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        
        # Configure Gemini
        genai.configure(api_key=api_key)
        
        # Initialize model
        self.model = genai.GenerativeModel('gemini-2.0-flash-exp')
        
        print("✅ Autonomous Exam Corrector initialized")
    
    def correct_exam_paper(self, image_path, output_file=None):
        """
        Autonomously correct any type of exam paper using Gemini Vision API.
        
        Args:
            image_path: Path to the exam paper image
            output_file: Optional output file for results
        """
        
        print(f"\n📸 Correcting exam paper: {image_path}")
        
        # Load and prepare image
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = Image.open(image_path)
        
        # Create autonomous correction prompt
        prompt = self._create_autonomous_prompt()
        
        try:
            # Send to Gemini
            print("🤖 Analyzing exam paper with Gemini...")
            response = self.model.generate_content([prompt, image])
            
            # Parse response
            correction_result = self._parse_response(response.text)
            
            # Save results in multiple formats
            if output_file:
                self._save_results(correction_result, output_file)
            
            return correction_result
            
        except Exception as e:
            print(f"❌ Error calling Gemini API: {e}")
            return None
    
    def _create_autonomous_prompt(self):
        """Create autonomous correction prompt for Gemini."""
        
        prompt = """
You are an expert exam corrector. Analyze this exam paper image and correct it autonomously.

**YOUR TASK:**
1. **IDENTIFY ALL QUESTIONS**: Find every question in the image (numbered or not)
2. **DETERMINE QUESTION TYPES**: Automatically detect if questions are:
   - Multiple Choice (A/B/C/D options with filled/marked answers)
   - Fill in the blanks (written answers in spaces)
   - Short answer questions
   - True/False questions
   - Any other type
3. **EXTRACT STUDENT ANSWERS**: Get what the student wrote/marked for each question
4. **DETERMINE CORRECT ANSWERS**: Use your knowledge to determine the correct answers
5. **EVALUATE AND SCORE**: Give appropriate marks based on correctness
6. **PROVIDE DETAILED FEEDBACK**: Explain scoring decisions

**SCORING GUIDELINES:**
- Multiple Choice: 1 point for correct, 0 for incorrect
- Fill in blanks: Partial credit possible (0.5 for partially correct)
- Short answers: Scale based on completeness and accuracy
- Be fair and consistent in marking

**OUTPUT FORMAT - Return ONLY valid JSON:**
```json
{
  "questions": [
    {
      "question_number": 1,
      "question_type": "Multiple Choice",
      "question_text": "What is the capital of France?",
      "student_answer": "A",
      "correct_answer": "A (Paris)",
      "marks_awarded": 1,
      "max_marks": 1,
      "feedback": "Correct answer"
    },
    {
      "question_number": 2,
      "question_type": "Fill in the blank",
      "question_text": "The chemical symbol for water is ____",
      "student_answer": "H2O",
      "correct_answer": "H2O",
      "marks_awarded": 1,
      "max_marks": 1,
      "feedback": "Perfect answer"
    }
  ],
  "summary": {
    "total_questions": 10,
    "total_marks_awarded": 8,
    "total_max_marks": 10,
    "percentage": 80.0,
    "grade": "B+"
  }
}
```

**IMPORTANT INSTRUCTIONS:**
- Analyze the image carefully to identify all questions and student responses
- Use your knowledge to determine correct answers - don't ask for answer keys
- Be thorough in extracting student handwriting and markings
- Give partial credit where appropriate
- Provide constructive feedback for each question
- Return ONLY the JSON response, no other text
- Ensure all data is accurate and complete
"""
        
        return prompt
    
    def _parse_response(self, response_text):
        """Parse Gemini response and extract results."""
        
        try:
            # Clean the response text
            response_text = response_text.strip()
            
            # Remove markdown code blocks if present
            if response_text.startswith('```json'):
                response_text = response_text[7:]
            if response_text.startswith('```'):
                response_text = response_text[3:]
            if response_text.endswith('```'):
                response_text = response_text[:-3]
            
            # Find JSON in the response
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            
            if start_idx != -1 and end_idx != -1:
                json_str = response_text[start_idx:end_idx]
                return json.loads(json_str)
            else:
                return {
                    "error": "Could not find JSON in response",
                    "raw_response": response_text
                }
                
        except json.JSONDecodeError as e:
            return {
                "error": f"JSON parsing error: {e}",
                "raw_response": response_text
            }
    
    def _save_results(self, results, output_file):
        """Save correction results in multiple formats."""
        
        base_name = Path(output_file).stem
        
        # 1. Save as JSON
        json_file = f"{base_name}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"💾 JSON results saved to: {json_file}")
        
        # 2. Save as CSV (for frontend)
        csv_file = f"{base_name}.csv"
        self._save_as_csv(results, csv_file)
        
        # 3. Save as readable text
        txt_file = f"{base_name}.txt"
        self._save_as_text(results, txt_file)
    
    def _save_as_csv(self, results, csv_file):
        """Save results in CSV format for frontend."""
        
        if "error" in results:
            print(f"❌ Cannot save CSV due to error in results")
            return
        
        try:
            with open(csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                # Header row
                writer.writerow([
                    'question_number', 'question_type', 'question_text', 
                    'student_answer', 'correct_answer', 'marks_awarded', 
                    'max_marks', 'feedback'
                ])
                
                # Data rows
                for question in results.get('questions', []):
                    writer.writerow([
                        question.get('question_number', ''),
                        question.get('question_type', ''),
                        question.get('question_text', ''),
                        question.get('student_answer', ''),
                        question.get('correct_answer', ''),
                        question.get('marks_awarded', 0),
                        question.get('max_marks', 0),
                        question.get('feedback', '')
                    ])
            
            print(f"📊 CSV results saved to: {csv_file}")
            
        except Exception as e:
            print(f"❌ Error saving CSV: {e}")
    
    def _save_as_text(self, results, txt_file):
        """Save results in readable text format."""
        
        try:
            with open(txt_file, 'w', encoding='utf-8') as f:
                f.write("AUTONOMOUS EXAM CORRECTION RESULTS\n")
                f.write("=" * 50 + "\n\n")
                
                if "error" in results:
                    f.write(f"ERROR: {results['error']}\n")
                    f.write(f"Raw Response: {results.get('raw_response', 'N/A')}\n")
                    return
                
                # Question-by-question results
                f.write("DETAILED QUESTION ANALYSIS:\n")
                f.write("-" * 40 + "\n")
                
                for question in results.get('questions', []):
                    q_num = question.get('question_number', '?')
                    q_type = question.get('question_type', 'Unknown')
                    q_text = question.get('question_text', 'N/A')
                    student = question.get('student_answer', 'N/A')
                    correct = question.get('correct_answer', 'N/A')
                    marks = question.get('marks_awarded', 0)
                    max_marks = question.get('max_marks', 0)
                    feedback = question.get('feedback', 'N/A')
                    
                    f.write(f"\nQ{q_num} ({q_type}):\n")
                    f.write(f"  Question: {q_text[:100]}{'...' if len(q_text) > 100 else ''}\n")
                    f.write(f"  Student Answer: {student}\n")
                    f.write(f"  Correct Answer: {correct}\n")
                    f.write(f"  Score: {marks}/{max_marks}\n")
                    f.write(f"  Feedback: {feedback}\n")
                
                # Summary
                summary = results.get('summary', {})
                f.write(f"\nOVERALL SUMMARY:\n")
                f.write("-" * 20 + "\n")
                f.write(f"Total Questions: {summary.get('total_questions', 'N/A')}\n")
                f.write(f"Total Score: {summary.get('total_marks_awarded', 'N/A')}/{summary.get('total_max_marks', 'N/A')}\n")
                f.write(f"Percentage: {summary.get('percentage', 'N/A')}%\n")
                f.write(f"Grade: {summary.get('grade', 'N/A')}\n")
            
            print(f"📄 Text results saved to: {txt_file}")
            
        except Exception as e:
            print(f"❌ Error saving text file: {e}")
    
    def print_results_summary(self, results):
        """Print a summary of the correction results."""
        
        if "error" in results:
            print(f"❌ Error: {results['error']}")
            return
        
        print(f"\n📊 EXAM CORRECTION SUMMARY")
        print("=" * 50)
        
        # Summary stats
        summary = results.get('summary', {})
        total_q = summary.get('total_questions', 0)
        awarded = summary.get('total_marks_awarded', 0)
        max_marks = summary.get('total_max_marks', 0)
        percentage = summary.get('percentage', 0)
        grade = summary.get('grade', 'N/A')
        
        print(f"📋 Questions: {total_q}")
        print(f"🎯 Score: {awarded}/{max_marks} ({percentage}%)")
        print(f"📈 Grade: {grade}")
        
        # Question breakdown
        print(f"\n📝 QUESTION BREAKDOWN:")
        print("-" * 30)
        
        question_types = {}
        for question in results.get('questions', []):
            q_type = question.get('question_type', 'Unknown')
            if q_type not in question_types:
                question_types[q_type] = {'count': 0, 'correct': 0}
            question_types[q_type]['count'] += 1
            if question.get('marks_awarded', 0) == question.get('max_marks', 0):
                question_types[q_type]['correct'] += 1
        
        for q_type, stats in question_types.items():
            accuracy = (stats['correct'] / stats['count'] * 100) if stats['count'] > 0 else 0
            print(f"{q_type}: {stats['correct']}/{stats['count']} ({accuracy:.1f}%)")


def load_env_file():
    """Load environment variables from .env file."""
    env_file = Path('.env')
    if env_file.exists():
        try:
            with open(env_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        key, value = line.split('=', 1)
                        os.environ[key.strip()] = value.strip()
            return True
        except Exception as e:
            print(f"Error loading .env file: {e}")
    return False


def main():
    """Main function to autonomously correct exam papers."""
    
    print("🤖 AUTONOMOUS EXAM CORRECTOR")
    print("=" * 40)
    
    # Load environment
    load_env_file()
    
    try:
        # Initialize corrector
        corrector = AutonomousExamCorrector()
        
        # Find exam papers
        exam_papers = [
            "test paper 1_page-0001.jpg",
            "test paper 1_page-0002.jpg"
        ]
        
        # Check which files exist
        available_papers = []
        for paper in exam_papers:
            if Path(paper).exists():
                available_papers.append(paper)
                print(f"✅ Found: {paper}")
            else:
                print(f"⚠️  Not found: {paper}")
        
        if not available_papers:
            print("\n❌ No exam paper images found!")
            return
        
        # Process each paper autonomously
        for paper in available_papers:
            print(f"\n{'='*60}")
            print(f"🔍 PROCESSING: {paper}")
            print('='*60)
            
            # Create output filename
            paper_name = Path(paper).stem.replace(' ', '_').replace('-', '_')
            output_file = f"autonomous_results_{paper_name}"
            
            # Correct the paper autonomously
            results = corrector.correct_exam_paper(
                image_path=paper,
                output_file=output_file
            )
            
            if results and "error" not in results:
                # Print summary
                corrector.print_results_summary(results)
                
                # Show file locations
                print(f"\n📁 RESULTS SAVED:")
                print(f"   📊 CSV (Frontend): {output_file}.csv")
                print(f"   📄 JSON: {output_file}.json")
                print(f"   📝 Text: {output_file}.txt")
                
            else:
                print(f"❌ Failed to process {paper}")
                if results and "error" in results:
                    print(f"   Error: {results['error']}")
        
        print(f"\n🎉 AUTONOMOUS CORRECTION COMPLETED!")
        print(f"📊 CSV files are ready for the frontend")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()