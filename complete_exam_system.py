#!/usr/bin/env python3
"""
Complete Exam Correction System
1. Autonomous correction with Gemini
2. Frontend dashboard to view results
"""

import os
import subprocess
import webbrowser
import time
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

def check_api_key():
    """Check if Gemini API key is available."""
    load_env_file()
    api_key = os.getenv('GEMINI_API_KEY')
    
    if not api_key or api_key == 'your-api-key-here':
        print("🔑 GEMINI API KEY REQUIRED")
        print("=" * 30)
        print("Get your API key from: https://aistudio.google.com/app/apikey")
        
        new_key = input("Enter your Gemini API key: ").strip()
        if not new_key:
            return False
        
        os.environ['GEMINI_API_KEY'] = new_key
        
        # Save to .env file
        try:
            with open('.env', 'w') as f:
                f.write(f"GEMINI_API_KEY={new_key}\n")
            print("✅ API key saved")
        except Exception as e:
            print(f"⚠️  Could not save to .env file: {e}")
    
    return True

def run_autonomous_correction():
    """Run the autonomous exam corrector."""
    
    print("\n🤖 RUNNING AUTONOMOUS EXAM CORRECTION")
    print("=" * 45)
    
    try:
        from autonomous_exam_corrector import AutonomousExamCorrector
        
        corrector = AutonomousExamCorrector()
        
        # Find exam papers
        exam_papers = [
            "test paper 1_page-0001.jpg",
            "test paper 1_page-0002.jpg"
        ]
        
        available_papers = [p for p in exam_papers if Path(p).exists()]
        
        if not available_papers:
            print("❌ No exam paper images found!")
            print("   Looking for: test paper 1_page-0001.jpg, test paper 1_page-0002.jpg")
            return False
        
        print(f"📸 Found {len(available_papers)} exam papers")
        
        # Process each paper
        for paper in available_papers:
            print(f"\n🔍 Processing: {paper}")
            
            paper_name = Path(paper).stem.replace(' ', '_').replace('-', '_')
            output_file = f"autonomous_results_{paper_name}"
            
            results = corrector.correct_exam_paper(
                image_path=paper,
                output_file=output_file
            )
            
            if results and "error" not in results:
                summary = results.get('summary', {})
                score = summary.get('total_marks_awarded', 0)
                max_score = summary.get('total_max_marks', 0)
                percentage = summary.get('percentage', 0)
                
                print(f"   ✅ Score: {score}/{max_score} ({percentage}%)")
            else:
                print(f"   ❌ Failed to process {paper}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in autonomous correction: {e}")
        return False

def start_frontend():
    """Start the frontend dashboard."""
    
    print("\n🌐 STARTING FRONTEND DASHBOARD")
    print("=" * 35)
    
    try:
        import http.server
        import socketserver
        import threading
        
        class CustomHandler(http.server.SimpleHTTPRequestHandler):
            def end_headers(self):
                self.send_header('Access-Control-Allow-Origin', '*')
                super().end_headers()
        
        port = 8000
        
        def run_server():
            with socketserver.TCPServer(("", port), CustomHandler) as httpd:
                httpd.serve_forever()
        
        # Start server in background
        server_thread = threading.Thread(target=run_server, daemon=True)
        server_thread.start()
        
        # Open browser
        time.sleep(1)
        url = f'http://localhost:{port}/exam_results_frontend.html'
        webbrowser.open(url)
        
        print(f"✅ Frontend started at: {url}")
        print(f"📊 Dashboard opened in your browser")
        
        return True
        
    except Exception as e:
        print(f"❌ Error starting frontend: {e}")
        return False

def main():
    """Main function for complete exam system."""
    
    print("🎯 COMPLETE AUTONOMOUS EXAM CORRECTION SYSTEM")
    print("=" * 55)
    
    # Step 1: Check API key
    if not check_api_key():
        print("❌ Cannot proceed without API key")
        return
    
    # Step 2: Run autonomous correction
    print("\n📋 STEP 1: Autonomous Exam Correction")
    correction_success = run_autonomous_correction()
    
    if not correction_success:
        print("❌ Correction failed. Cannot proceed to frontend.")
        return
    
    # Step 3: Start frontend
    print("\n📋 STEP 2: Frontend Dashboard")
    frontend_success = start_frontend()
    
    if frontend_success:
        print(f"\n🎉 SYSTEM READY!")
        print("=" * 20)
        print("✅ Exam papers corrected autonomously")
        print("✅ Results dashboard opened in browser")
        print("📊 CSV files generated for data export")
        
        print(f"\n📁 Generated Files:")
        csv_files = list(Path('.').glob('autonomous_results_*.csv'))
        for csv_file in csv_files:
            print(f"   - {csv_file.name}")
        
        print(f"\n🔧 Instructions:")
        print("1. The dashboard is now open in your browser")
        print("2. Use 'Load Results' to upload CSV files")
        print("3. View detailed question-by-question analysis")
        print("4. Export data for further processing")
        
        input("\nPress Enter to stop the server...")
    else:
        print("❌ Frontend failed to start")

if __name__ == "__main__":
    main()