#!/usr/bin/env python3
"""
MCQ Exam Paper Corrector using Gemini 2.0 Flash API
Specialized for multiple choice questions with filled boxes (A, B, C, D)
"""

import os
import json
import csv
from pathlib import Path
import google.generativeai as genai
from PIL import Image

class MCQGeminiCorrector:
    def __init__(self):
        """Initialize Gemini API client for MCQ correction."""
        
        # Get API key from environment
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        
        # Configure Gemini
        genai.configure(api_key=api_key)
        
        # Initialize model
        self.model = genai.GenerativeModel('gemini-2.0-flash-exp')
        
        print("✅ Gemini 2.0 Flash initialized for MCQ correction")
    
    def correct_mcq_paper(self, image_path, answer_key=None, marks_per_question=1, output_file=None):
        """
        Correct an MCQ exam paper using Gemini Vision API.
        
        Args:
            image_path: Path to the answered exam paper image
            answer_key: Dict with correct answers {1: 'A', 2: 'B', etc.}
            marks_per_question: Marks awarded for each correct answer
            output_file: Optional output file for results
        """
        
        print(f"\n📸 Correcting MCQ paper: {image_path}")
        
        # Load and prepare image
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = Image.open(image_path)
        
        # Create MCQ-specific correction prompt
        prompt = self._create_mcq_prompt(answer_key, marks_per_question)
        
        try:
            # Send to Gemini
            print("🤖 Analyzing MCQ answers with Gemini...")
            response = self.model.generate_content([prompt, image])
            
            # Parse response
            correction_result = self._parse_mcq_response(response.text)
            
            # Save results in multiple formats
            if output_file:
                self._save_mcq_results(correction_result, output_file)
            
            return correction_result
            
        except Exception as e:
            print(f"❌ Error calling Gemini API: {e}")
            return None
    
    def _create_mcq_prompt(self, answer_key=None, marks_per_question=1):
        """Create MCQ-specific correction prompt for Gemini."""
        
        prompt = f"""
You are analyzing a multiple choice question (MCQ) exam paper. The student has filled in boxes/circles next to options A, B, C, or D for each question.

**YOUR TASK:**
1. **IDENTIFY ALL QUESTIONS**: Find every question number (1, 2, 3, etc.)
2. **DETECT STUDENT ANSWERS**: For each question, identify which option (A, B, C, or D) the student has marked/filled
3. **COMPARE WITH ANSWER KEY**: Check if the student's answer matches the correct answer
4. **CALCULATE MARKS**: Award {marks_per_question} mark(s) for correct answers, 0 for incorrect

**IMPORTANT INSTRUCTIONS:**
- Look carefully for filled/marked boxes, circles, or any indication next to options A, B, C, D
- If multiple options are marked for one question, consider it incorrect (0 marks)
- If no option is clearly marked, record as "No Answer" (0 marks)
- Be very precise in identifying which option is selected

**OUTPUT FORMAT - Return ONLY valid JSON:**
```json
{{
  "student_answers": [
    {{
      "question_number": 1,
      "student_answer": "A",
      "correct_answer": "B",
      "marks_awarded": 0
    }},
    {{
      "question_number": 2,
      "student_answer": "C", 
      "correct_answer": "C",
      "marks_awarded": {marks_per_question}
    }}
  ],
  "summary": {{
    "total_questions": 10,
    "correct_answers": 7,
    "total_marks": 7,
    "percentage": 70.0
  }}
}}
```

**ANSWER KEY PROVIDED:**"""

        if answer_key:
            prompt += "\n"
            for q_num, correct_ans in answer_key.items():
                prompt += f"Question {q_num}: {correct_ans}\n"
        else:
            prompt += "\nNo answer key provided - use your knowledge to determine correct answers.\n"
        
        prompt += """
**CRITICAL**: 
- Return ONLY the JSON response, no other text
- Ensure all question numbers are sequential
- Double-check that student answers are exactly A, B, C, D, or "No Answer"
- Verify marks calculation is correct
"""
        
        return prompt
    
    def _parse_mcq_response(self, response_text):
        """Parse Gemini response and extract MCQ results."""
        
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
                # If no JSON found, return error
                return {
                    "error": "Could not find JSON in response",
                    "raw_response": response_text
                }
                
        except json.JSONDecodeError as e:
            return {
                "error": f"JSON parsing error: {e}",
                "raw_response": response_text
            }
    
    def _save_mcq_results(self, results, output_file):
        """Save MCQ correction results in multiple formats."""
        
        base_name = Path(output_file).stem
        
        # 1. Save as JSON
        json_file = f"{base_name}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"💾 JSON results saved to: {json_file}")
        
        # 2. Save as CSV (Supabase format)
        csv_file = f"{base_name}.csv"
        self._save_as_csv(results, csv_file)
        
        # 3. Save as readable text
        txt_file = f"{base_name}.txt"
        self._save_as_text(results, txt_file)
    
    def _save_as_csv(self, results, csv_file):
        """Save results in CSV format for Supabase."""
        
        if "error" in results:
            print(f"❌ Cannot save CSV due to error in results")
            return
        
        try:
            with open(csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                # Header row
                writer.writerow(['question_number', 'correct_answer', 'student_answer', 'marks_awarded'])
                
                # Data rows
                for answer in results.get('student_answers', []):
                    writer.writerow([
                        answer.get('question_number', ''),
                        answer.get('correct_answer', ''),
                        answer.get('student_answer', ''),
                        answer.get('marks_awarded', 0)
                    ])
            
            print(f"📊 CSV results saved to: {csv_file}")
            
        except Exception as e:
            print(f"❌ Error saving CSV: {e}")
    
    def _save_as_text(self, results, txt_file):
        """Save results in readable text format."""
        
        try:
            with open(txt_file, 'w', encoding='utf-8') as f:
                f.write("MCQ EXAM CORRECTION RESULTS\n")
                f.write("=" * 50 + "\n\n")
                
                if "error" in results:
                    f.write(f"ERROR: {results['error']}\n")
                    f.write(f"Raw Response: {results.get('raw_response', 'N/A')}\n")
                    return
                
                # Question-by-question results
                f.write("QUESTION-BY-QUESTION ANALYSIS:\n")
                f.write("-" * 30 + "\n")
                
                for answer in results.get('student_answers', []):
                    q_num = answer.get('question_number', '?')
                    student = answer.get('student_answer', 'N/A')
                    correct = answer.get('correct_answer', 'N/A')
                    marks = answer.get('marks_awarded', 0)
                    status = "✓" if marks > 0 else "✗"
                    
                    f.write(f"Q{q_num}: Student={student} | Correct={correct} | Marks={marks} {status}\n")
                
                # Summary
                summary = results.get('summary', {})
                f.write(f"\nSUMMARY:\n")
                f.write("-" * 10 + "\n")
                f.write(f"Total Questions: {summary.get('total_questions', 'N/A')}\n")
                f.write(f"Correct Answers: {summary.get('correct_answers', 'N/A')}\n")
                f.write(f"Total Marks: {summary.get('total_marks', 'N/A')}\n")
                f.write(f"Percentage: {summary.get('percentage', 'N/A')}%\n")
            
            print(f"📄 Text results saved to: {txt_file}")
            
        except Exception as e:
            print(f"❌ Error saving text file: {e}")
    
    def print_results_table(self, results):
        """Print results in a nice table format."""
        
        if "error" in results:
            print(f"❌ Error: {results['error']}")
            return
        
        print(f"\n📊 MCQ CORRECTION RESULTS")
        print("=" * 60)
        print(f"{'Q#':<4} {'Student':<8} {'Correct':<8} {'Marks':<6} {'Status':<6}")
        print("-" * 60)
        
        for answer in results.get('student_answers', []):
            q_num = answer.get('question_number', '?')
            student = answer.get('student_answer', 'N/A')
            correct = answer.get('correct_answer', 'N/A')
            marks = answer.get('marks_awarded', 0)
            status = "✓" if marks > 0 else "✗"
            
            print(f"{q_num:<4} {student:<8} {correct:<8} {marks:<6} {status:<6}")
        
        # Summary
        summary = results.get('summary', {})
        print("-" * 60)
        print(f"TOTAL: {summary.get('correct_answers', 'N/A')}/{summary.get('total_questions', 'N/A')} correct")
        print(f"MARKS: {summary.get('total_marks', 'N/A')} | PERCENTAGE: {summary.get('percentage', 'N/A')}%")


def main():
    """Main function to correct MCQ papers."""
    
    print("🎯 MCQ EXAM CORRECTOR WITH GEMINI")
    print("=" * 50)
    
    try:
        # Initialize corrector
        corrector = MCQGeminiCorrector()
        
        # Define answer key (modify as needed)
        answer_key = {
            1: 'A',
            2: 'B', 
            3: 'C',
            4: 'D',
            5: 'A',
            6: 'B',
            7: 'C',
            8: 'D',
            9: 'A',
            10: 'B'
            # Add more questions as needed
        }
        
        # Process exam papers
        exam_papers = ["1.jpg", "2.jpg"]
        
        for paper in exam_papers:
            if Path(paper).exists():
                print(f"\n{'='*60}")
                
                # Correct the MCQ paper
                results = corrector.correct_mcq_paper(
                    image_path=paper,
                    answer_key=answer_key,
                    marks_per_question=1,
                    output_file=f"mcq_results_{Path(paper).stem}"
                )
                
                if results:
                    # Print results table
                    corrector.print_results_table(results)
                else:
                    print(f"❌ Failed to correct {paper}")
            else:
                print(f"⚠️  Image not found: {paper}")
        
        print(f"\n🎉 MCQ correction completed!")
        print(f"📁 Results saved in JSON, CSV, and TXT formats")
        print(f"📊 CSV files are ready for Supabase import")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print(f"\n💡 Make sure to set your GEMINI_API_KEY environment variable")


if __name__ == "__main__":
    main()