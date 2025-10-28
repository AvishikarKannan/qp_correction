#!/usr/bin/env python3
"""
Improved Detection with Noise Removal and Better Filtering
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
import re
from exam_correction_pipeline import ExamCorrectionPipeline


class ImprovedQuestionDetector:
    """Enhanced question detection with noise removal and intelligent filtering."""
    
    def __init__(self):
        self.min_question_area = 5000  # Minimum area for a valid question region
        self.max_question_area = 200000  # Maximum area to avoid full-page regions
        self.min_text_density = 0.02  # Minimum text density ratio
        self.question_patterns = [
            r'\b\d+\s*[\.\)]\s*',  # Question numbers like "1.", "2)", etc.
            r'\b[A-Z]\s*[\.\)]\s*',  # Sub-questions like "A.", "B)", etc.
            r'choose|select|find|calculate|solve|write|answer|explain',  # Question keywords
            r'what|which|how|why|when|where'  # Question words
        ]
    
    def preprocess_image(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply preprocessing to improve detection quality."""
        print("  Applying image preprocessing...")
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Noise removal
        # 1. Gaussian blur to reduce noise
        denoised = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # 2. Morphological opening to remove small noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        denoised = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel)
        
        # 3. Bilateral filter to preserve edges while reducing noise
        denoised = cv2.bilateralFilter(denoised, 9, 75, 75)
        
        # Enhance text contrast
        # 1. CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # 2. Adaptive thresholding for better text separation
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        return enhanced, binary
    
    def detect_text_regions_advanced(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Advanced text region detection with noise filtering."""
        print("  Detecting text regions with advanced filtering...")
        
        # Preprocess image
        enhanced, binary = self.preprocess_image(image)
        
        # Text region detection using multiple methods
        regions = []
        
        # Method 1: Morphological text detection
        regions.extend(self._detect_morphological_text(binary))
        
        # Method 2: Contour-based detection with filtering
        regions.extend(self._detect_contour_text(binary))
        
        # Method 3: Line-based text detection
        regions.extend(self._detect_line_based_text(enhanced))
        
        # Filter and merge regions
        filtered_regions = self._filter_and_merge_regions(regions, image)
        
        print(f"    Found {len(filtered_regions)} filtered text regions")
        return filtered_regions
    
    def _detect_morphological_text(self, binary: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect text using morphological operations."""
        # Create kernels for text detection
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        
        # Detect horizontal and vertical lines
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
        vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
        
        # Combine to get text regions
        text_mask = cv2.bitwise_or(horizontal_lines, vertical_lines)
        
        # Dilate to connect nearby text
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        text_mask = cv2.dilate(text_mask, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(text_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w > 50 and h > 20:  # Minimum size filter
                regions.append((x, y, w, h))
        
        return regions
    
    def _detect_contour_text(self, binary: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect text using contour analysis."""
        # Invert binary image for text detection
        inverted = cv2.bitwise_not(binary)
        
        # Find contours
        contours, _ = cv2.findContours(inverted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:  # Filter small contours
                x, y, w, h = cv2.boundingRect(contour)
                
                # Filter by aspect ratio and size
                aspect_ratio = w / h
                if 0.1 < aspect_ratio < 20 and w > 30 and h > 15:
                    regions.append((x, y, w, h))
        
        return regions
    
    def _detect_line_based_text(self, enhanced: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect text regions based on text line analysis."""
        # Apply edge detection
        edges = cv2.Canny(enhanced, 50, 150, apertureSize=3)
        
        # Detect lines using HoughLinesP
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=30, maxLineGap=10)
        
        if lines is None:
            return []
        
        # Group lines into text regions
        h, w = enhanced.shape
        line_groups = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Calculate line properties
            length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            angle = np.arctan2(y2-y1, x2-x1) * 180 / np.pi
            
            # Filter horizontal-ish lines (text lines)
            if abs(angle) < 15 and length > 50:
                line_groups.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
        
        # Convert line groups to regions
        regions = []
        for x1, y1, x2, y2 in line_groups:
            # Expand around the line to create a text region
            padding = 15
            x = max(0, x1 - padding)
            y = max(0, y1 - padding)
            w = min(w - x, x2 - x1 + 2*padding)
            h = min(h - y, 2*padding + 10)  # Height for text line
            
            if w > 60 and h > 20:
                regions.append((x, y, w, h))
        
        return regions
    
    def _filter_and_merge_regions(self, regions: List[Tuple[int, int, int, int]], 
                                 image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Filter out noise and merge overlapping regions."""
        if not regions:
            return []
        
        h, w = image.shape[:2]
        
        # Step 1: Basic size filtering
        size_filtered = []
        for x, y, width, height in regions:
            area = width * height
            
            # Filter by area
            if self.min_question_area <= area <= self.max_question_area:
                # Filter by dimensions
                if width > 80 and height > 30 and width < w * 0.9 and height < h * 0.4:
                    # Filter by aspect ratio
                    aspect_ratio = width / height
                    if 0.5 < aspect_ratio < 15:
                        size_filtered.append((x, y, width, height))
        
        print(f"    After size filtering: {len(size_filtered)} regions")
        
        # Step 2: Content-based filtering
        content_filtered = []
        for x, y, width, height in size_filtered:
            # Extract region for analysis
            region = image[y:y+height, x:x+width]
            
            if self._is_valid_question_region(region):
                content_filtered.append((x, y, width, height))
        
        print(f"    After content filtering: {len(content_filtered)} regions")
        
        # Step 3: Merge overlapping regions
        merged = self._merge_overlapping_regions(content_filtered)
        
        print(f"    After merging: {len(merged)} regions")
        
        # Step 4: Sort by position (top to bottom, left to right)
        merged.sort(key=lambda box: (box[1], box[0]))
        
        return merged
    
    def _is_valid_question_region(self, region: np.ndarray) -> bool:
        """Determine if a region contains valid question content."""
        if region.size == 0:
            return False
        
        # Convert to grayscale if needed
        if len(region.shape) == 3:
            gray_region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        else:
            gray_region = region
        
        # Calculate text density (ratio of dark pixels)
        _, binary_region = cv2.threshold(gray_region, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        text_pixels = np.sum(binary_region == 0)  # Dark pixels (text)
        total_pixels = binary_region.size
        text_density = text_pixels / total_pixels
        
        # Filter by text density
        if text_density < self.min_text_density or text_density > 0.8:
            return False
        
        # Check for question-like patterns using OCR
        try:
            # Simple OCR check (you can improve this)
            from exam_correction_pipeline import ExamCorrectionPipeline
            pipeline = ExamCorrectionPipeline()
            
            if pipeline.ocr_model is not None:
                # Quick OCR to check content
                from PIL import Image
                pil_image = Image.fromarray(cv2.cvtColor(region, cv2.COLOR_BGR2RGB) if len(region.shape) == 3 else region)
                
                inputs = pipeline.ocr_processor(pil_image, return_tensors="pt")
                with torch.no_grad():
                    generated_ids = pipeline.ocr_model.generate(**inputs, max_length=50)
                    text = pipeline.ocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                
                # Check if text contains question-like patterns
                text_lower = text.lower()
                
                # Reject if it's just roll number, name, or empty
                reject_patterns = [
                    r'^roll\s*no',
                    r'^name\s*:',
                    r'^date\s*:',
                    r'^\s*$',  # Empty or whitespace only
                    r'^[0-9\s\.\-\(\)]+$',  # Only numbers and punctuation
                ]
                
                for pattern in reject_patterns:
                    if re.match(pattern, text_lower.strip()):
                        return False
                
                # Accept if it contains question-like patterns
                for pattern in self.question_patterns:
                    if re.search(pattern, text_lower):
                        return True
                
                # Accept if it has reasonable length and complexity
                if len(text.strip()) > 10 and len(text.split()) > 3:
                    return True
                
                return False
            
        except Exception:
            # If OCR fails, use basic heuristics
            pass
        
        # Fallback: accept based on text density and size
        return True
    
    def _merge_overlapping_regions(self, regions: List[Tuple[int, int, int, int]], 
                                  overlap_threshold: float = 0.3) -> List[Tuple[int, int, int, int]]:
        """Merge overlapping regions."""
        if len(regions) <= 1:
            return regions
        
        def calculate_overlap(box1, box2):
            x1, y1, w1, h1 = box1
            x2, y2, w2, h2 = box2
            
            # Calculate intersection
            xi1 = max(x1, x2)
            yi1 = max(y1, y2)
            xi2 = min(x1 + w1, x2 + w2)
            yi2 = min(y1 + h1, y2 + h2)
            
            if xi2 <= xi1 or yi2 <= yi1:
                return 0
            
            intersection = (xi2 - xi1) * (yi2 - yi1)
            union = w1 * h1 + w2 * h2 - intersection
            
            return intersection / union if union > 0 else 0
        
        def merge_boxes(box1, box2):
            x1, y1, w1, h1 = box1
            x2, y2, w2, h2 = box2
            
            x_min = min(x1, x2)
            y_min = min(y1, y2)
            x_max = max(x1 + w1, x2 + w2)
            y_max = max(y1 + h1, y2 + h2)
            
            return (x_min, y_min, x_max - x_min, y_max - y_min)
        
        merged = []
        used = set()
        
        for i, region1 in enumerate(regions):
            if i in used:
                continue
            
            current_region = region1
            merged_any = True
            
            while merged_any:
                merged_any = False
                for j, region2 in enumerate(regions):
                    if j <= i or j in used:
                        continue
                    
                    if calculate_overlap(current_region, region2) > overlap_threshold:
                        current_region = merge_boxes(current_region, region2)
                        used.add(j)
                        merged_any = True
            
            merged.append(current_region)
            used.add(i)
        
        return merged
    
    def detect_questions_improved(self, image_path: str, output_dir: str = "improved_regions") -> List[Dict]:
        """Main method for improved question detection."""
        print(f"🔍 Improved question detection for: {image_path}")
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        h, w = image.shape[:2]
        print(f"  Image size: {w}x{h}")
        
        # Detect regions using improved method
        regions = self.detect_text_regions_advanced(image)
        
        # Create region dictionaries and save cropped images
        detected_regions = []
        for i, (x, y, width, height) in enumerate(regions):
            # Ensure coordinates are within image bounds
            x = max(0, x)
            y = max(0, y)
            x2 = min(w, x + width)
            y2 = min(h, y + height)
            
            if x2 > x and y2 > y:  # Valid region
                cropped = image[y:y2, x:x2]
                
                region_filename = f"improved_region_{i+1}.jpg"
                region_path = Path(output_dir) / region_filename
                cv2.imwrite(str(region_path), cropped)
                
                detected_regions.append({
                    'region_id': f'Q{i+1}',
                    'bbox': [x, y, x2, y2],
                    'confidence': 0.90,  # High confidence for improved detection
                    'cropped_image_path': str(region_path),
                    'cropped_image': cropped,
                    'area': width * height,
                    'aspect_ratio': width / height
                })
        
        # Create visualization
        self._create_visualization(image_path, detected_regions, output_dir)
        
        print(f"✅ Detected {len(detected_regions)} improved regions")
        return detected_regions
    
    def _create_visualization(self, image_path: str, regions: List[Dict], output_dir: str):
        """Create visualization of detected regions."""
        image = cv2.imread(image_path)
        
        for i, region in enumerate(regions):
            bbox = region['bbox']
            x1, y1, x2, y2 = bbox
            
            # Draw rectangle
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
            
            # Add label with region info
            label = f"Q{i+1} ({region['area']}px²)"
            cv2.putText(image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (0, 255, 0), 2)
        
        # Save visualization
        output_path = Path(output_dir) / "improved_detection_visualization.jpg"
        cv2.imwrite(str(output_path), image)
        print(f"  📊 Visualization saved: {output_path}")


def test_improved_detection():
    """Test the improved detection on your images."""
    print("🚀 Testing Improved Question Detection")
    print("=" * 50)
    
    detector = ImprovedQuestionDetector()
    
    for image_name in ["1.jpg", "2.jpg"]:
        if Path(image_name).exists():
            print(f"\n📸 Processing {image_name}...")
            
            # Run improved detection
            output_dir = f"improved_output_{image_name.split('.')[0]}"
            regions = detector.detect_questions_improved(image_name, output_dir)
            
            print(f"\n📊 Results for {image_name}:")
            print(f"   Regions detected: {len(regions)}")
            
            # Show region details
            for region in regions[:5]:  # Show first 5
                bbox = region['bbox']
                area = region['area']
                ratio = region['aspect_ratio']
                print(f"   {region['region_id']}: {bbox[2]-bbox[0]}x{bbox[3]-bbox[1]} "
                      f"(area: {area}, ratio: {ratio:.2f})")
            
            if len(regions) > 5:
                print(f"   ... and {len(regions) - 5} more regions")
        
        else:
            print(f"❌ Image {image_name} not found")


if __name__ == "__main__":
    import torch
    test_improved_detection()