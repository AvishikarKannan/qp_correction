#!/usr/bin/env python3
"""
Simple exam paper correction using Gemini 2.0 Flash API
"""

import os
import json
import base64
from pathlib import Path
import google.generativeai as genai
from PIL import Image

class GeminiExamCorrector:
    def __init__(self):
        """Initialize Gemini API client."""
        
        # Get API key from environment
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        
        # Configure Gemini
        genai.configure(api_key=api_key)
        
        # Initialize model
        self.model = genai.GenerativeModel('gemini-2.0-flash-exp')
        
        print("✅ Gemini 2.0 Flash initialized successfully")
    
    def correct_exam_paper(self, image_path, model_answers=None, output_file=None):
        """
        Correct an exam paper using Gemini Vision API.
        
        Args:
            image_path: Path to the exam paper image
            model_answers: Optional dict of correct answers
            output_file: Optional output file for results
        """
        
        print(f"\n📸 Correcting exam paper: {image_path}")
        
        # Load and prepare image
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = Image.open(image_path)
        
        # Create correction prompt
        prompt = self._create_correction_prompt(model_answers)
        
        try:
            # Send to Gemini
            print("🤖 Sending to Gemini API...")
            response = self.model.generate_content([prompt, image])
            
            # Parse response
            correction_result = self._parse_response(response.text)
            
            # Save results
            if output_file:
                self._save_results(correction_result, output_file)
            
            return correction_result
            
        except Exception as e:
            print(f"❌ Error calling Gemini API: {e}")
            return None
    
    def _create_correction_prompt(self, model_answers=None):
        """Create the correction prompt for Gemini."""
        
        base_prompt = """
You are an expert exam corrector. Please analyze this exam paper image and:

1. **IDENTIFY QUESTIONS**: Find all questions in the image and number them (Q1, Q2, etc.)

2. **EXTRACT STUDENT ANSWERS**: For each question, extract what the student wrote/marked as their answer

3. **EVALUATE ANSWERS**: 
   - If model answers are provided, compare student answers against them
   - If no model answers provided, use your knowledge to evaluate correctness
   - Give partial credit where appropriate
   - Explain reasoning for each score

4. **PROVIDE SCORING**: 
   - Score each question (e.g., 2/5 points)
   - Calculate total score
   - Show percentage

5. **FORMAT RESPONSE** as JSON:
```json
{
  "questions": [
    {
      "question_number": "Q1",
      "question_text": "extracted question text",
      "student_answer": "what student wrote",
      "correct_answer": "correct answer",
      "score": "points earned",
      "max_points": "total possible points",
      "feedback": "explanation of scoring"
    }
  ],
  "total_score": "sum of all points earned",
  "max_total": "sum of all possible points", 
  "percentage": "percentage score",
  "overall_feedback": "general comments"
}
```

**IMPORTANT**: 
- Be thorough in extracting all visible text
- Handle handwritten text carefully
- Give constructive feedback
- If text is unclear, mention it in feedback
"""

        if model_answers:
            model_answers_text = "\n**MODEL ANSWERS PROVIDED:**\n"
            for q, answer in model_answers.items():
                model_answers_text += f"- {q}: {answer}\n"
            base_prompt += model_answers_text
        
        return base_prompt
    
    def _parse_response(self, response_text):
        """Parse Gemini response and extract JSON."""
        
        try:
            # Try to find JSON in the response
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            
            if start_idx != -1 and end_idx != -1:
                json_str = response_text[start_idx:end_idx]
                return json.loads(json_str)
            else:
                # If no JSON found, return raw response
                return {
                    "raw_response": response_text,
                    "error": "Could not parse JSON from response"
                }
                
        except json.JSONDecodeError as e:
            return {
                "raw_response": response_text,
                "error": f"JSON parsing error: {e}"
            }
    
    def _save_results(self, results, output_file):
        """Save correction results to file."""
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Results saved to: {output_file}")
    
    def print_results(self, results):
        """Print correction results in a readable format."""
        
        if "error" in results:
            print(f"❌ Error: {results['error']}")
            print(f"Raw response: {results.get('raw_response', 'N/A')}")
            return
        
        print(f"\n📊 EXAM CORRECTION RESULTS")
        print("=" * 50)
        
        if "questions" in results:
            for q in results["questions"]:
                print(f"\n{q.get('question_number', 'Q?')}: {q.get('question_text', 'N/A')[:60]}...")
                print(f"   Student Answer: {q.get('student_answer', 'N/A')}")
                print(f"   Correct Answer: {q.get('correct_answer', 'N/A')}")
                print(f"   Score: {q.get('score', 'N/A')}/{q.get('max_points', 'N/A')}")
                print(f"   Feedback: {q.get('feedback', 'N/A')}")
        
        print(f"\n🎯 FINAL SCORE")
        print(f"   Total: {results.get('total_score', 'N/A')}/{results.get('max_total', 'N/A')}")
        print(f"   Percentage: {results.get('percentage', 'N/A')}%")
        
        if "overall_feedback" in results:
            print(f"\n💬 Overall Feedback:")
            print(f"   {results['overall_feedback']}")


def main():
    """Main function to correct exam papers."""
    
    print("🚀 GEMINI EXAM CORRECTOR")
    print("=" * 40)
    
    try:
        # Initialize corrector
        corrector = GeminiExamCorrector()
        
        # Define model answers (optional)
        model_answers = {
            "Q1": "Polarization is the process by which light waves are restricted to vibrate in a single plane",
            "Q2": "True - Light can be polarized using polarizing filters",
            "Q3": "The answer depends on the specific question content",
            # Add more as needed
        }
        
        # Correct both exam papers
        for image_file in ["1.jpg", "2.jpg"]:
            if Path(image_file).exists():
                print(f"\n{'='*60}")
                
                # Correct the paper
                results = corrector.correct_exam_paper(
                    image_path=image_file,
                    model_answers=model_answers,
                    output_file=f"gemini_correction_{Path(image_file).stem}.json"
                )
                
                if results:
                    # Print results
                    corrector.print_results(results)
                else:
                    print(f"❌ Failed to correct {image_file}")
            else:
                print(f"⚠️  Image not found: {image_file}")
        
        print(f"\n🎉 Exam correction completed!")
        print(f"📁 Results saved as gemini_correction_*.json files")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print(f"\n💡 Make sure to set your GEMINI_API_KEY environment variable:")
        print(f"   export GEMINI_API_KEY='your-api-key-here'")


if __name__ == "__main__":
    main()