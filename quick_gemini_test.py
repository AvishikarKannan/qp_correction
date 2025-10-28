#!/usr/bin/env python3
"""
Quick test of Gemini exam correction
"""

import os
from gemini_exam_corrector import GeminiExamCorrector

def quick_test():
    """Quick test with minimal setup."""
    
    # Check for API key
    if not os.getenv('GEMINI_API_KEY'):
        print("❌ Please set GEMINI_API_KEY environment variable first")
        print("   Example: set GEMINI_API_KEY=your-api-key-here")
        return
    
    try:
        # Initialize corrector
        corrector = GeminiExamCorrector()
        
        # Test on first available image
        test_image = "1.jpg" if os.path.exists("1.jpg") else "2.jpg"
        
        if not os.path.exists(test_image):
            print("❌ No exam paper images found (1.jpg or 2.jpg)")
            return
        
        print(f"🧪 Testing Gemini correction on {test_image}")
        
        # Simple model answers
        model_answers = {
            "Q1": "Polarization restricts light waves to vibrate in one plane",
            "Q2": "True",
            "Q3": "Depends on the specific question"
        }
        
        # Correct the paper
        result = corrector.correct_exam_paper(
            image_path=test_image,
            model_answers=model_answers,
            output_file=f"quick_test_result.json"
        )
        
        if result:
            corrector.print_results(result)
            print(f"\n✅ Test completed! Results saved to quick_test_result.json")
        else:
            print("❌ Test failed")
            
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    quick_test()