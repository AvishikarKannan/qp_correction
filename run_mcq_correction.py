#!/usr/bin/env python3
"""
Simple MCQ correction runner
"""

import os
from pathlib import Path

def setup_and_run():
    """Setup and run MCQ correction."""
    
    print("🎯 MCQ EXAM PAPER CORRECTOR")
    print("=" * 40)
    
    # Check for API key
    if not os.getenv('GEMINI_API_KEY'):
        print("🔑 Setting up Gemini API key...")
        api_key = input("Enter your Gemini API key: ").strip()
        
        if not api_key:
            print("❌ No API key provided")
            return
        
        os.environ['GEMINI_API_KEY'] = api_key
        print("✅ API key set")
    
    try:
        from mcq_gemini_corrector import MCQGeminiCorrector
        
        # Initialize corrector
        corrector = MCQGeminiCorrector()
        
        # Get answer key from user
        print("\n📋 Enter the correct answers for your MCQ paper:")
        print("   Format: Question number followed by correct option (A/B/C/D)")
        print("   Example: 1 A, 2 B, 3 C, etc.")
        print("   Press Enter when done, or type 'skip' to use default answers")
        
        answer_key = {}
        question_num = 1
        
        while True:
            user_input = input(f"Q{question_num} correct answer (A/B/C/D) or 'done': ").strip().upper()
            
            if user_input in ['DONE', 'SKIP', '']:
                break
            
            if user_input in ['A', 'B', 'C', 'D']:
                answer_key[question_num] = user_input
                question_num += 1
            else:
                print("   Please enter A, B, C, D, or 'done'")
        
        # Use default if no answers provided
        if not answer_key:
            print("📝 Using default answer key (modify in the script if needed)")
            answer_key = {
                1: 'A', 2: 'B', 3: 'C', 4: 'D', 5: 'A',
                6: 'B', 7: 'C', 8: 'D', 9: 'A', 10: 'B'
            }
        
        print(f"\n✅ Answer key set for {len(answer_key)} questions")
        
        # Find and process exam papers
        exam_papers = []
        for img in ["1.jpg", "2.jpg"]:
            if Path(img).exists():
                exam_papers.append(img)
        
        if not exam_papers:
            print("❌ No exam paper images found (looking for 1.jpg, 2.jpg)")
            return
        
        print(f"📸 Found {len(exam_papers)} exam paper(s): {', '.join(exam_papers)}")
        
        # Process each paper
        for paper in exam_papers:
            print(f"\n🔍 Processing {paper}...")
            
            results = corrector.correct_mcq_paper(
                image_path=paper,
                answer_key=answer_key,
                marks_per_question=1,
                output_file=f"mcq_results_{Path(paper).stem}"
            )
            
            if results and "error" not in results:
                corrector.print_results_table(results)
                
                # Show file locations
                base_name = f"mcq_results_{Path(paper).stem}"
                print(f"\n📁 Results saved:")
                print(f"   📊 CSV (for Supabase): {base_name}.csv")
                print(f"   📄 JSON: {base_name}.json") 
                print(f"   📝 Text: {base_name}.txt")
            else:
                print(f"❌ Failed to process {paper}")
                if results and "error" in results:
                    print(f"   Error: {results['error']}")
        
        print(f"\n🎉 MCQ correction completed!")
        print(f"💡 The CSV files contain 3 columns as requested:")
        print(f"   - question_number")
        print(f"   - correct_answer") 
        print(f"   - student_answer")
        print(f"   - marks_awarded")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    setup_and_run()