#!/usr/bin/env python3
"""
Load environment variables and run MCQ corrector
"""

import os
from pathlib import Path

def load_env_file():
    """Load environment variables from .env file."""
    
    env_file = Path('.env')
    if not env_file.exists():
        return False
    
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
    """Main function to load env and run corrector."""
    
    print("🔧 LOADING ENVIRONMENT AND RUNNING MCQ CORRECTOR")
    print("=" * 55)
    
    # Try to load from .env file
    if load_env_file():
        print("✅ Loaded environment from .env file")
    else:
        print("⚠️  No .env file found")
    
    # Check if API key is set
    api_key = os.getenv('GEMINI_API_KEY')
    
    if not api_key or api_key == 'your-api-key-here':
        print("\n🔑 GEMINI API KEY SETUP REQUIRED")
        print("=" * 35)
        print("1. Get your API key from: https://aistudio.google.com/app/apikey")
        print("2. Either:")
        print("   a) Edit the .env file and replace 'your-api-key-here' with your actual key")
        print("   b) Or enter it now:")
        
        new_key = input("\nEnter your Gemini API key (or press Enter to skip): ").strip()
        
        if new_key:
            os.environ['GEMINI_API_KEY'] = new_key
            print("✅ API key set for this session")
            
            # Optionally save to .env file
            save_choice = input("Save to .env file for future use? (y/n): ").strip().lower()
            if save_choice == 'y':
                try:
                    with open('.env', 'w') as f:
                        f.write(f"# Gemini API Configuration\n")
                        f.write(f"# Get your API key from: https://aistudio.google.com/app/apikey\n")
                        f.write(f"GEMINI_API_KEY={new_key}\n")
                    print("✅ API key saved to .env file")
                except Exception as e:
                    print(f"❌ Could not save to .env file: {e}")
        else:
            print("❌ No API key provided. Cannot proceed.")
            return
    else:
        print(f"✅ API key found: {api_key[:10]}...")
    
    # Now run the MCQ corrector
    print(f"\n🚀 STARTING MCQ CORRECTION")
    print("=" * 30)
    
    try:
        from mcq_gemini_corrector import main as run_mcq_corrector
        run_mcq_corrector()
    except Exception as e:
        print(f"❌ Error running MCQ corrector: {e}")

if __name__ == "__main__":
    main()