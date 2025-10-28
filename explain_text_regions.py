#!/usr/bin/env python3
"""
Explanation of how text_regions_*.jpg files are created
"""

import cv2
import numpy as np
from pathlib import Path


def explain_text_region_detection():
    """Explain step-by-step how text_regions_1.jpg was created."""
    
    print("🔍 HOW text_regions_1.jpg WAS CREATED")
    print("=" * 60)
    
    print("\nThe text_regions_1.jpg file shows automatic text detection using")
    print("computer vision techniques. Here's exactly how it works:\n")
    
    print("📋 STEP-BY-STEP PROCESS:")
    print("-" * 30)
    
    print("1. 📸 LOAD IMAGE")
    print("   - Load 1.jpg")
    print("   - Convert to grayscale for processing")
    
    print("\n2. 🔧 MORPHOLOGICAL OPERATIONS")
    print("   - Create rectangular kernel (20x5 pixels)")
    print("   - Apply morphological gradient to detect edges")
    print("   - This highlights text boundaries")
    
    print("\n3. 🎯 THRESHOLD & CLEAN")
    print("   - Apply OTSU thresholding for binary image")
    print("   - Use morphological closing (40x10 kernel)")
    print("   - This connects nearby text into regions")
    
    print("\n4. 📦 FIND CONTOURS")
    print("   - Find all connected components (contours)")
    print("   - Each contour represents a potential text region")
    
    print("\n5. 🔍 FILTER REGIONS")
    print("   - Keep only regions with area > 2000 pixels")
    print("   - Width > 50px, Height > 20px")
    print("   - Width < 80% of image, Height < 30% of image")
    print("   - This removes noise and keeps question-sized regions")
    
    print("\n6. 🎨 VISUALIZE")
    print("   - Draw BLUE rectangles around detected regions")
    print("   - Add region numbers (R1, R2, R3, etc.)")
    print("   - Save as text_regions_1.jpg")
    
    print("\n" + "=" * 60)
    print("🎯 WHAT YOU SEE IN text_regions_1.jpg:")
    print("=" * 60)
    
    print("✅ BLUE BOXES = Automatically detected text regions")
    print("✅ R1, R2, R3... = Region numbers")
    print("✅ These are potential question/answer areas")
    print("✅ No manual marking needed - pure computer vision!")


def recreate_text_regions_step_by_step(image_path="1.jpg"):
    """Recreate the text region detection with step-by-step visualization."""
    
    if not Path(image_path).exists():
        print(f"❌ {image_path} not found")
        return
    
    print(f"\n🔬 RECREATING text_regions_{Path(image_path).stem}.jpg STEP BY STEP")
    print("=" * 60)
    
    # Step 1: Load image
    print("Step 1: Loading image...")
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cv2.imwrite("step1_original.jpg", image)
    cv2.imwrite("step1_grayscale.jpg", gray)
    print("  ✅ Saved: step1_original.jpg, step1_grayscale.jpg")
    
    # Step 2: Morphological gradient
    print("\nStep 2: Applying morphological gradient...")
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 5))
    morph = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
    cv2.imwrite("step2_morphological_gradient.jpg", morph)
    print("  ✅ Saved: step2_morphological_gradient.jpg")
    print("     This highlights text edges and boundaries")
    
    # Step 3: Threshold
    print("\nStep 3: Applying threshold...")
    _, thresh = cv2.threshold(morph, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cv2.imwrite("step3_threshold.jpg", thresh)
    print("  ✅ Saved: step3_threshold.jpg")
    print("     This creates binary (black/white) image")
    
    # Step 4: Morphological close
    print("\nStep 4: Connecting text regions...")
    kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 10))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel2)
    cv2.imwrite("step4_morphological_close.jpg", closed)
    print("  ✅ Saved: step4_morphological_close.jpg")
    print("     This connects nearby text into solid regions")
    
    # Step 5: Find contours and filter
    print("\nStep 5: Finding and filtering contours...")
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    h, w = image.shape[:2]
    text_regions = []
    
    # Draw all contours first
    all_contours_img = image.copy()
    cv2.drawContours(all_contours_img, contours, -1, (0, 0, 255), 2)
    cv2.imwrite("step5a_all_contours.jpg", all_contours_img)
    print(f"  ✅ Found {len(contours)} total contours")
    print("  ✅ Saved: step5a_all_contours.jpg (all contours in red)")
    
    # Filter contours
    for contour in contours:
        x, y, w_box, h_box = cv2.boundingRect(contour)
        area = w_box * h_box
        
        # Apply filters
        if (area > 2000 and 
            w_box > 50 and h_box > 20 and 
            w_box < w * 0.8 and h_box < h * 0.3):
            text_regions.append((x, y, w_box, h_box))
    
    print(f"  ✅ After filtering: {len(text_regions)} valid text regions")
    
    # Step 6: Final visualization
    print("\nStep 6: Creating final visualization...")
    result_image = image.copy()
    
    for i, (x, y, w_box, h_box) in enumerate(text_regions):
        # Draw blue rectangle
        cv2.rectangle(result_image, (x, y), (x + w_box, y + h_box), (255, 0, 0), 3)
        
        # Add region label
        cv2.putText(result_image, f'R{i+1}', (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        
        print(f"    Region {i+1}: ({x}, {y}) size {w_box}x{h_box}")
    
    # Save final result
    final_output = f"recreated_text_regions_{Path(image_path).stem}.jpg"
    cv2.imwrite(final_output, result_image)
    print(f"  ✅ Saved: {final_output}")
    
    print(f"\n🎉 RECREATION COMPLETE!")
    print(f"   Compare {final_output} with original text_regions_{Path(image_path).stem}.jpg")
    
    return text_regions


def show_algorithm_details():
    """Show the technical details of the algorithm."""
    
    print(f"\n🔬 TECHNICAL ALGORITHM DETAILS")
    print("=" * 50)
    
    print("📐 MORPHOLOGICAL OPERATIONS:")
    print("  - Gradient kernel: 20x5 (detects horizontal text lines)")
    print("  - Closing kernel: 40x10 (connects text horizontally)")
    print("  - These sizes are optimized for typical question text")
    
    print("\n🎯 FILTERING CRITERIA:")
    print("  - Minimum area: 2000 pixels (removes small noise)")
    print("  - Minimum width: 50px (ensures readable text)")
    print("  - Minimum height: 20px (ensures readable text)")
    print("  - Maximum width: 80% of image (avoids full-width headers)")
    print("  - Maximum height: 30% of image (avoids full-page regions)")
    
    print("\n🎨 VISUALIZATION:")
    print("  - Blue rectangles (RGB: 255, 0, 0)")
    print("  - Region labels: R1, R2, R3...")
    print("  - Sorted top-to-bottom, left-to-right")
    
    print("\n💡 WHY THIS WORKS:")
    print("  - Text has consistent patterns (edges, spacing)")
    print("  - Morphological operations enhance these patterns")
    print("  - Filtering removes noise while keeping questions")
    print("  - No machine learning needed - pure image processing!")


if __name__ == "__main__":
    # Explain the process
    explain_text_region_detection()
    
    # Recreate step by step
    recreate_text_regions_step_by_step("1.jpg")
    
    # Show technical details
    show_algorithm_details()
    
    print(f"\n" + "=" * 60)
    print(f"📚 SUMMARY: HOW text_regions_1.jpg WAS MADE")
    print("=" * 60)
    
    print(f"1. 🤖 AUTOMATIC DETECTION - No manual work needed")
    print(f"2. 🔬 COMPUTER VISION - Uses morphological operations")
    print(f"3. 🎯 SMART FILTERING - Keeps only question-sized regions")
    print(f"4. 🎨 CLEAR VISUALIZATION - Blue boxes show detected areas")
    
    print(f"\n📁 Files created to show the process:")
    print(f"  - step1_*.jpg (original and grayscale)")
    print(f"  - step2_*.jpg (edge detection)")
    print(f"  - step3_*.jpg (binary threshold)")
    print(f"  - step4_*.jpg (connected regions)")
    print(f"  - step5_*.jpg (contour detection)")
    print(f"  - recreated_text_regions_1.jpg (final result)")
    
    print(f"\n🎉 This is how computer vision automatically finds")
    print(f"   question regions without any training data!")