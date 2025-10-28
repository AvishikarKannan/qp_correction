#!/usr/bin/env python3
"""
Analyze the actual question paper images to understand the layout
"""

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


def analyze_image(image_path):
    """Analyze an image to understand its structure."""
    print(f"\nAnalyzing {image_path}...")
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not load {image_path}")
        return
    
    h, w = image.shape[:2]
    print(f"Image dimensions: {w}x{h}")
    
    # Convert to grayscale for analysis
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Find contours to detect potential answer boxes
    # Apply threshold to get binary image
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"Found {len(contours)} contours")
    
    # Filter contours by area to find potential answer boxes
    min_area = 1000  # Minimum area for answer boxes
    max_area = (w * h) // 4  # Maximum area (quarter of image)
    
    potential_boxes = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area < area < max_area:
            x, y, w_box, h_box = cv2.boundingRect(contour)
            aspect_ratio = w_box / h_box
            # Filter by aspect ratio (answer boxes shouldn't be too thin)
            if 0.2 < aspect_ratio < 5.0:
                potential_boxes.append((x, y, w_box, h_box, area))
    
    print(f"Found {len(potential_boxes)} potential answer boxes")
    
    # Sort by area (largest first)
    potential_boxes.sort(key=lambda x: x[4], reverse=True)
    
    # Draw boxes on image for visualization
    result_image = image.copy()
    for i, (x, y, w_box, h_box, area) in enumerate(potential_boxes[:10]):  # Show top 10
        cv2.rectangle(result_image, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
        cv2.putText(result_image, f'{i+1}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        print(f"  Box {i+1}: ({x}, {y}, {w_box}, {h_box}) Area: {area}")
    
    # Save analyzed image
    output_path = f"analyzed_{Path(image_path).name}"
    cv2.imwrite(output_path, result_image)
    print(f"Saved analysis to {output_path}")
    
    return potential_boxes


def detect_text_regions_advanced(image_path):
    """Advanced text region detection using morphological operations."""
    print(f"\nAdvanced analysis of {image_path}...")
    
    image = cv2.imread(image_path)
    if image is None:
        return []
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply morphological operations to detect text regions
    # Create kernel for morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 5))
    
    # Apply morphological gradient
    morph = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
    
    # Apply threshold
    _, thresh = cv2.threshold(morph, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Apply morphological close to connect text regions
    kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 10))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel2)
    
    # Find contours
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours
    h, w = image.shape[:2]
    text_regions = []
    
    for contour in contours:
        x, y, w_box, h_box = cv2.boundingRect(contour)
        area = w_box * h_box
        
        # Filter by size and aspect ratio
        if (area > 2000 and 
            w_box > 50 and h_box > 20 and 
            w_box < w * 0.8 and h_box < h * 0.3):
            text_regions.append((x, y, w_box, h_box))
    
    # Sort by position (top to bottom, left to right)
    text_regions.sort(key=lambda box: (box[1], box[0]))
    
    print(f"Found {len(text_regions)} text regions")
    
    # Draw regions on image
    result_image = image.copy()
    for i, (x, y, w_box, h_box) in enumerate(text_regions):
        cv2.rectangle(result_image, (x, y), (x + w_box, y + h_box), (255, 0, 0), 2)
        cv2.putText(result_image, f'R{i+1}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        print(f"  Region {i+1}: ({x}, {y}, {w_box}, {h_box})")
    
    # Save result
    output_path = f"text_regions_{Path(image_path).name}"
    cv2.imwrite(output_path, result_image)
    print(f"Saved text regions to {output_path}")
    
    return text_regions


if __name__ == "__main__":
    print("=" * 60)
    print("QUESTION PAPER LAYOUT ANALYSIS")
    print("=" * 60)
    
    # Analyze both images
    for image_path in ["1.jpg", "2.jpg"]:
        if Path(image_path).exists():
            # Basic contour analysis
            boxes1 = analyze_image(image_path)
            
            # Advanced text region detection
            regions = detect_text_regions_advanced(image_path)
            
            print(f"\nSummary for {image_path}:")
            print(f"  Contour-based boxes: {len(boxes1) if boxes1 else 0}")
            print(f"  Text regions: {len(regions)}")
        else:
            print(f"Image {image_path} not found")
    
    print("\n" + "=" * 60)
    print("Analysis complete! Check the analyzed_*.jpg and text_regions_*.jpg files")
    print("=" * 60)