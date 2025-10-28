#!/usr/bin/env python3
"""
MCQ Corrector for specific test paper images
"""

import os
from pathlib import Path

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

def setup_api_key():
    """Setup Gemini API key."""
    
    # Try to load from .env file
    load_env_file()
    
    api_key = os.getenv('GEMINI_API_KEY')
    
    if not api_key or api_key == 'your-api-key-here':
        print("🔑 GEMINI API KEY SETUP")
        print("=" * 25)
        print("Get your API key from: https://aistudio.google.com/app/apikey")
        
        new_key = input("Enter your Gemini API key: ").strip()
        
        if not new_key:
            print("❌ No API key provided")
            return False
        
        os.environ['GEMINI_API_KEY'] = new_key
        print("✅ API key set")
        
        # Save to .env file
        try:
            with open('.env', 'w') as f:
                f.write(f"GEMINI_API_KEY={new_key}\n")
            print("✅ API key saved to .env file")
        except Exception as e:
            print(f"⚠️  Could not save to .env file: {e}")
    
    return True

def main():
    """Main function to correct the specific test papers."""
    
    print("🎯 TEST PAPER MCQ CORRECTOR")
    print("=" * 35)
    
    # Setup API key
    if not setup_api_key():
        return
    
    try:
        from mcq_gemini_corrector import MCQGeminiCorrector
        
        # Initialize corrector
        corrector = MCQGeminiCorrector()
        
        # Define test paper files
        test_papers = [
            "test paper 1_page-0001.jpg",
            "test paper 1_page-0002.jpg"
        ]
        
        # Check which files exist
        available_papers = []
        for paper in test_papers:
            if Path(paper).exists():
                available_papers.append(paper)
                print(f"✅ Found: {paper}")
            else:
                print(f"❌ Not found: {paper}")
        
        if not available_papers:
            print("\n❌ No test paper images found!")
            print("   Make sure the following files are in the current directory:")
            for paper in test_papers:
                print(f"   - {paper}")
            return
        
        # Get answer key from user
        print(f"\n📋 ANSWER KEY SETUP")
        print("=" * 20)
        print("Enter the correct answers for your MCQ questions:")
        print("Format: A, B, C, or D for each question")
        print("Press Enter after each answer, type 'done' when finished")
        
        answer_key = {}
        question_num = 1
        
        while True:
            user_input = input(f"Q{question_num} correct answer (A/B/C/D) or 'done': ").strip().upper()
            
            if user_input in ['DONE', '']:
                break
            
            if user_input in ['A', 'B', 'C', 'D']:
                answer_key[question_num] = user_input
                question_num += 1
                print(f"   ✅ Q{question_num-1}: {user_input}")
            else:
                print("   Please enter A, B, C, D, or 'done'")
        
        # Use default if no answers provided
        if not answer_key:
            print("📝 No answer key provided. Using sample answers (modify as needed):")
            answer_key = {
                1: 'A', 2: 'B', 3: 'C', 4: 'D', 5: 'A',
                6: 'B', 7: 'C', 8: 'D', 9: 'A', 10: 'B',
                11: 'C', 12: 'D', 13: 'A', 14: 'B', 15: 'C',
                16: 'D', 17: 'A', 18: 'B', 19: 'C', 20: 'D'
            }
            for q, ans in list(answer_key.items())[:10]:
                print(f"   Q{q}: {ans}")
            if len(answer_key) > 10:
                print(f"   ... and {len(answer_key)-10} more")
        
        print(f"\n✅ Answer key set for {len(answer_key)} questions")
        
        # Process each test paper
        for paper in available_papers:
            print(f"\n{'='*60}")
            print(f"🔍 PROCESSING: {paper}")
            print('='*60)
            
            # Create output filename
            paper_name = Path(paper).stem.replace(' ', '_').replace('-', '_')
            output_file = f"results_{paper_name}"
            
            # Correct the paper
            results = corrector.correct_mcq_paper(
                image_path=paper,
                answer_key=answer_key,
                marks_per_question=1,
                output_file=output_file
            )
            
            if results and "error" not in results:
                # Print results table
                corrector.print_results_table(results)
                
                # Show file locations
                print(f"\n📁 RESULTS SAVED:")
                print(f"   📊 CSV (Supabase): {output_file}.csv")
                print(f"   📄 JSON: {output_file}.json")
                print(f"   📝 Text: {output_file}.txt")
                
                # Show summary
                summary = results.get('summary', {})
                total_q = summary.get('total_questions', 0)
                correct = summary.get('correct_answers', 0)
                percentage = summary.get('percentage', 0)
                
                print(f"\n🎯 SUMMARY FOR {paper}:")
                print(f"   Questions: {total_q}")
                print(f"   Correct: {correct}")
                print(f"   Score: {percentage}%")
                
            else:
                print(f"❌ Failed to process {paper}")
                if results and "error" in results:
                    print(f"   Error: {results['error']}")
                    print(f"   Raw response: {results.get('raw_response', 'N/A')[:200]}...")
        
        print(f"\n🎉 TEST PAPER CORRECTION COMPLETED!")
        print(f"📊 CSV files are ready for Supabase import")
        print(f"💡 Each CSV contains: question_number, correct_answer, student_answer, marks_awarded")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()