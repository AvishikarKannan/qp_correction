#!/usr/bin/env python3
"""
Startup script for the complete exam portal system
"""

import os
import sys
import time
import webbrowser
import threading
import subprocess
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
        print("GEMINI API KEY REQUIRED")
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
            print("API key saved")
        except Exception as e:
            print(f"Could not save to .env file: {e}")
    
    return True

def start_api_server():
    """Start the Flask API server."""
    try:
        # Import and run the server
        import exam_api_server
        exam_api_server.app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False)
    except Exception as e:
        print(f"Error starting API server: {e}")

def open_browser():
    """Open the browser after a delay."""
    time.sleep(2)
    webbrowser.open('http://localhost:5000')

def main():
    """Main function to start the complete system."""
    
    print("EXAM PORTAL SYSTEM STARTUP")
    print("=" * 40)
    
    # Check API key
    if not check_api_key():
        print("Cannot proceed without API key")
        return
    
    # Check required files
    required_files = [
        'exam_portal_system.html',
        'exam_api_server.py'
    ]
    
    missing_files = [f for f in required_files if not Path(f).exists()]
    if missing_files:
        print(f"Missing required files: {missing_files}")
        return
    
    print("\nStarting Exam Portal System...")
    print("- API Server: http://localhost:5000")
    print("- Frontend: http://localhost:5000")
    print("- Press Ctrl+C to stop")
    
    # Start browser in background
    browser_thread = threading.Thread(target=open_browser, daemon=True)
    browser_thread.start()
    
    # Start API server (this will block)
    try:
        start_api_server()
    except KeyboardInterrupt:
        print("\nShutting down...")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()