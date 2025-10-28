#!/usr/bin/env python3
"""
Setup environment and run Gemini exam corrector
"""

import os
import sys
from pathlib import Path

def setup_environment():
    """Setup environment for Gemini API."""
    
    print("🔧 SETTING UP GEMINI ENVIRONMENT")
    print("=" * 40)
    
    # Check if API key is already set
    if os.getenv('GEMINI_API_KEY'):
        print("✅ GEMINI_API_KEY already set in environment")
        return True
    
    # Prompt user for API key
    print("🔑 Gemini API Key Setup")
    print("   You need a Gemini API key from: https://aistudio.google.com/app/apikey")
    print("   The key should start with 'AIza...'")
    
    api_key = input("\n   Enter your Gemini API key: ").strip()
    
    if not api_key:
        print("❌ No API key provided")
        return False
    
    if not api_key.startswith('AIza'):
        print("⚠️  Warning: API key doesn't start with 'AIza' - this might be incorrect")
    
    # Set environment variable for this session
    os.environ['GEMINI_API_KEY'] = api_key
    print("✅ API key set for this session")
    
    return True

def run_gemini_corrector():
    """Run the Gemini exam corrector."""
    
    print("\n🚀 RUNNING GEMINI EXAM CORRECTOR")
    print("=" * 40)
    
    try:
        # Import and run the corrector
        from gemini_exam_corrector import GeminiExamCorrector
        
        # Initialize corrector
        corrector = GeminiExamCorrector()
        
        # Define some sample model answers
        model_answers = {
            "Q1": "Polarization is the process by which light waves are restricted to vibrate in a single plane perpendicular to the direction of propagation",
            "Q2": "True - Light can be polarized using various methods including polarizing filters, reflection, and scattering",
            "Q3": "The degree of polarization depends on the angle of incidence and the refractive indices of the materials involved",
        }
        
        # Process available exam papers
        exam_papers = ["1.jpg", "2.jpg"]
        results = {}
        
        for paper in exam_papers:
            if Path(paper).exists():
                print(f"\n📄 Processing {paper}...")
                
                result = corrector.correct_exam_paper(
                    image_path=paper,
                    model_answers=model_answers,
                    output_file=f"gemini_correction_{Path(paper).stem}.json"
                )
                
                if result:
                    results[paper] = result
                    print(f"✅ {paper} corrected successfully")
                    
                    # Print summary
                    if "total_score" in result and "max_total" in result:
                        score = result.get("total_score", "N/A")
                        max_score = result.get("max_total", "N/A") 
                        percentage = result.get("percentage", "N/A")
                        print(f"   📊 Score: {score}/{max_score} ({percentage}%)")
                else:
                    print(f"❌ Failed to correct {paper}")
            else:
                print(f"⚠️  {paper} not found")
        
        # Summary
        print(f"\n🎉 CORRECTION COMPLETED!")
        print(f"   Papers processed: {len(results)}")
        print(f"   Results saved as: gemini_correction_*.json")
        
        return results
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return None
    except Exception as e:
        print(f"❌ Error running corrector: {e}")
        return None

def main():
    """Main function."""
    
    print("🤖 GEMINI EXAM PAPER CORRECTOR")
    print("=" * 50)
    
    # Step 1: Setup environment
    if not setup_environment():
        print("❌ Environment setup failed")
        return
    
    # Step 2: Run corrector
    results = run_gemini_corrector()
    
    if results:
        print(f"\n✅ SUCCESS! Check the JSON files for detailed results.")
    else:
        print(f"\n❌ FAILED! Check your API key and internet connection.")

if __name__ == "__main__":
    main()