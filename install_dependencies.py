#!/usr/bin/env python3
"""
Installation script for the Exam Correction Pipeline
"""

import subprocess
import sys
import os


def install_package(package):
    """Install a package using pip."""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        return True
    except subprocess.CalledProcessError:
        return False


def main():
    """Install all required dependencies."""
    print("=" * 60)
    print("EXAM CORRECTION PIPELINE - DEPENDENCY INSTALLER")
    print("=" * 60)
    
    # Required packages with specific versions for compatibility
    packages = [
        "numpy==1.24.3",
        "opencv-python==4.8.1.78", 
        "torch>=2.0.0",
        "ultralytics>=8.0.0",
        "transformers>=4.30.0",
        "sentence-transformers>=2.2.0",
        "pillow>=9.5.0",
        "scikit-learn>=1.3.0"
    ]
    
    print("Installing required packages...")
    print("-" * 40)
    
    failed_packages = []
    
    for package in packages:
        print(f"Installing {package}...")
        if install_package(package):
            print(f"✓ {package} installed successfully")
        else:
            print(f"✗ Failed to install {package}")
            failed_packages.append(package)
        print()
    
    print("=" * 60)
    if failed_packages:
        print("INSTALLATION COMPLETED WITH ERRORS")
        print("Failed packages:")
        for package in failed_packages:
            print(f"  - {package}")
        print("\nTry installing failed packages manually:")
        for package in failed_packages:
            print(f"  pip install {package}")
    else:
        print("ALL DEPENDENCIES INSTALLED SUCCESSFULLY!")
        print("\nYou can now run the pipeline:")
        print("  python exam_correction_pipeline.py")
        print("  python demo_with_real_answers.py")
    
    print("=" * 60)


if __name__ == "__main__":
    main()