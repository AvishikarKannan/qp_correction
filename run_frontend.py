#!/usr/bin/env python3
"""
Simple web server to serve the exam results frontend
"""

import http.server
import socketserver
import webbrowser
import os
from pathlib import Path
import threading
import time

class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # Add CORS headers to allow file access
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

def start_server(port=8000):
    """Start the web server."""
    
    try:
        with socketserver.TCPServer(("", port), CustomHTTPRequestHandler) as httpd:
            print(f"🌐 Starting web server at http://localhost:{port}")
            print(f"📊 Exam Results Dashboard will open automatically")
            print(f"📁 Available CSV files:")
            
            # List available CSV files
            csv_files = list(Path('.').glob('autonomous_results_*.csv'))
            if csv_files:
                for csv_file in csv_files:
                    print(f"   - {csv_file.name}")
            else:
                print("   - No autonomous results found. Run autonomous_exam_corrector.py first.")
            
            print(f"\n🔧 Controls:")
            print(f"   - Press Ctrl+C to stop the server")
            print(f"   - Use 'Load Results' button to upload CSV files")
            print(f"   - Use 'Load Sample Data' for demo")
            
            # Open browser after a short delay
            def open_browser():
                time.sleep(1)
                webbrowser.open(f'http://localhost:{port}/exam_results_frontend.html')
            
            threading.Thread(target=open_browser, daemon=True).start()
            
            # Start serving
            httpd.serve_forever()
            
    except KeyboardInterrupt:
        print(f"\n👋 Server stopped")
    except OSError as e:
        if "Address already in use" in str(e):
            print(f"❌ Port {port} is already in use. Trying port {port + 1}...")
            start_server(port + 1)
        else:
            print(f"❌ Error starting server: {e}")

def main():
    """Main function to start the frontend server."""
    
    print("🚀 EXAM RESULTS FRONTEND SERVER")
    print("=" * 40)
    
    # Check if frontend file exists
    if not Path('exam_results_frontend.html').exists():
        print("❌ Frontend file not found: exam_results_frontend.html")
        return
    
    # Check for CSV results
    csv_files = list(Path('.').glob('autonomous_results_*.csv'))
    
    if not csv_files:
        print("⚠️  No autonomous results found.")
        print("💡 Run 'python autonomous_exam_corrector.py' first to generate results.")
        
        choice = input("\nDo you want to start the server anyway? (y/n): ").strip().lower()
        if choice != 'y':
            return
    
    # Start the server
    start_server()

if __name__ == "__main__":
    main()