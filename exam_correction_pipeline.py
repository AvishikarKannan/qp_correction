#!/usr/bin/env python3
"""
Automatic Exam Paper Correction Pipeline

A modular pipeline for correcting scanned answer sheets using:
1. YOLOv8 for layout detection
2. TrOCR/PARSeq for text extraction
3. Sentence-BERT for semantic similarity evaluation
"""

import os
import json
import csv
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

import torch
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from transformers import AutoProcessor, AutoModelForVision2Seq
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class ExamCorrectionPipeline:
    """Main pipeline class for automatic exam correction."""
    
    def __init__(self, 
                 yolo_model_path: str = "yolov8n.pt",
                 ocr_model_name: str = "microsoft/trocr-base-handwritten",
                 similarity_model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the pipeline with model configurations.
        
        Args:
            yolo_model_path: Path to YOLOv8 model weights
            ocr_model_name: Hugging Face model name for OCR
            similarity_model_name: Sentence transformer model name
        """
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        
        # Initialize models
        self.yolo_model = None
        self.ocr_processor = None
        self.ocr_model = None
        self.similarity_model = None
        
        self._load_models(yolo_model_path, ocr_model_name, similarity_model_name)
    
    def _load_models(self, yolo_path: str, ocr_name: str, similarity_name: str):
        """Load all required models."""
        print("Loading models...")
        
        # Load YOLOv8 model
        try:
            self.yolo_model = YOLO(yolo_path)
            print(f"✓ YOLOv8 model loaded: {yolo_path}")
        except Exception as e:
            print(f"Warning: Could not load YOLOv8 model: {e}")
            print("Using mock detection for demonstration")
        
        # Load OCR model (TrOCR or PARSeq)
        try:
            if "parseq" in ocr_name.lower():
                # For PARSeq models
                self.ocr_processor = AutoProcessor.from_pretrained(ocr_name)
                self.ocr_model = AutoModelForVision2Seq.from_pretrained(ocr_name)
            else:
                # For TrOCR models
                from transformers import TrOCRProcessor, VisionEncoderDecoderModel
                self.ocr_processor = TrOCRProcessor.from_pretrained(ocr_name)
                self.ocr_model = VisionEncoderDecoderModel.from_pretrained(ocr_name)
            
            self.ocr_model.to(self.device)
            print(f"✓ OCR model loaded: {ocr_name}")
        except Exception as e:
            print(f"Warning: Could not load OCR model: {e}")
        
        # Load similarity model
        try:
            self.similarity_model = SentenceTransformer(similarity_name)
            print(f"✓ Similarity model loaded: {similarity_name}")
        except Exception as e:
            print(f"Warning: Could not load similarity model: {e}")
    
    def detect_layout(self, image_path: str, output_dir: str = "detected_regions") -> List[Dict]:
        """
        Detect and crop answer regions from the exam paper image.
        
        Args:
            image_path: Path to the input image
            output_dir: Directory to save cropped regions
            
        Returns:
            List of dictionaries containing region info and cropped images
        """
        print(f"Detecting layout in: {image_path}")
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        detected_regions = []
        
        # Try YOLO first
        yolo_success = False
        if self.yolo_model is not None:
            results = self.yolo_model(image_path)
            
            # Check if any detections were found
            if len(results[0].boxes) > 0:
                for i, result in enumerate(results[0].boxes.data):
                    x1, y1, x2, y2, conf, cls = result.cpu().numpy()
                    
                    # Crop the detected region
                    cropped = image[int(y1):int(y2), int(x1):int(x2)]
                    
                    # Save cropped region
                    region_filename = f"region_{i+1}.jpg"
                    region_path = os.path.join(output_dir, region_filename)
                    cv2.imwrite(region_path, cropped)
                    
                    detected_regions.append({
                        'region_id': f'Q{i+1}',
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(conf),
                        'cropped_image_path': region_path,
                        'cropped_image': cropped
                    })
                yolo_success = True
        
        # If YOLO didn't work or found very few regions, use custom detection
        if not yolo_success or len(detected_regions) < 3:
            if yolo_success and len(detected_regions) > 0:
                print(f"YOLO found only {len(detected_regions)} regions, supplementing with custom detection...")
            else:
                print("Using custom question paper detection...")
            
            custom_regions = self._detect_answer_regions_custom(image, output_dir)
            
            # If YOLO found some regions, combine them with custom detection
            if yolo_success and len(detected_regions) > 0:
                # Add custom regions that don't overlap with YOLO regions
                for custom_region in custom_regions:
                    overlap = False
                    for yolo_region in detected_regions:
                        if self._regions_overlap(custom_region['bbox'], yolo_region['bbox']):
                            overlap = True
                            break
                    if not overlap:
                        detected_regions.append(custom_region)
            else:
                detected_regions = custom_regions
        
        print(f"✓ Detected {len(detected_regions)} regions")
        return detected_regions
    
    def _detect_answer_regions_custom(self, image: np.ndarray, output_dir: str) -> List[Dict]:
        """
        Custom detection method specifically for question paper layouts.
        
        Args:
            image: Input image as numpy array
            output_dir: Directory to save cropped regions
            
        Returns:
            List of detected regions
        """
        h, w = image.shape[:2]
        
        print(f"  Image size: {w}x{h}")
        print("  Using improved detection with noise filtering...")
        
        # Use improved detection method
        try:
            from improved_detection import ImprovedQuestionDetector
            detector = ImprovedQuestionDetector()
            
            # Save image temporarily for improved detector
            temp_path = "temp_detection_image.jpg"
            cv2.imwrite(temp_path, image)
            
            # Run improved detection
            improved_regions = detector.detect_questions_improved(temp_path, output_dir)
            
            # Clean up temp file
            if Path(temp_path).exists():
                Path(temp_path).unlink()
            
            return improved_regions
            
        except ImportError:
            print("  Improved detection not available, using fallback methods...")
            
        # Fallback to original methods if improved detection fails
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Method 1: Detect text regions using morphological operations
        morph_regions = self._detect_text_regions_morphology(image, gray)
        print(f"  Morphological detection: {len(morph_regions)} regions")
        
        # Method 2: Detect answer boxes using contour detection
        contour_regions = self._detect_answer_boxes_contours(image, gray)
        print(f"  Contour detection: {len(contour_regions)} regions")
        
        # Method 3: Detect using edge-based approach
        edge_regions = self._detect_regions_edge_based(image, gray)
        print(f"  Edge-based detection: {len(edge_regions)} regions")
        
        # Combine all methods
        all_regions = morph_regions + contour_regions + edge_regions
        
        # If still not enough regions, use intelligent grid detection
        if len(all_regions) < 5:
            grid_regions = self._detect_grid_based_intelligent(image)
            all_regions.extend(grid_regions)
            print(f"  Added grid-based regions: {len(grid_regions)}")
        
        # Sort regions by position (top to bottom, left to right)
        all_regions.sort(key=lambda box: (box[1], box[0]))
        
        # Remove overlapping regions
        filtered_regions = self._remove_overlapping_regions(all_regions, overlap_threshold=0.4)
        print(f"  After filtering overlaps: {len(filtered_regions)} regions")
        
        # Apply content-based filtering to remove noise
        content_filtered = self._filter_noise_regions(filtered_regions, image)
        print(f"  After noise filtering: {len(content_filtered)} regions")
        
        # Limit to reasonable number of regions
        final_regions = content_filtered[:15]  # Reasonable limit
        
        # Create region dictionaries and save cropped images
        detected_regions = []
        for i, (x, y, w_box, h_box) in enumerate(final_regions):
            # Ensure coordinates are within image bounds
            x = max(0, x)
            y = max(0, y)
            x2 = min(w, x + w_box)
            y2 = min(h, y + h_box)
            
            if x2 > x and y2 > y and (x2-x) > 50 and (y2-y) > 30:  # Stricter size requirements
                cropped = image[y:y2, x:x2]
                
                region_filename = f"region_{i+1}.jpg"
                region_path = os.path.join(output_dir, region_filename)
                cv2.imwrite(region_path, cropped)
                
                detected_regions.append({
                    'region_id': f'Q{i+1}',
                    'bbox': [x, y, x2, y2],
                    'confidence': 0.85,  # Custom detection confidence
                    'cropped_image_path': region_path,
                    'cropped_image': cropped
                })
        
        return detected_regions
    
    def _filter_noise_regions(self, regions: List[Tuple[int, int, int, int]], 
                             image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Filter out noise regions like roll numbers, empty spaces, etc."""
        if not regions:
            return []
        
        filtered = []
        h, w = image.shape[:2]
        
        for x, y, width, height in regions:
            # Size-based filtering
            area = width * height
            aspect_ratio = width / height
            
            # Skip very small or very large regions
            if area < 3000 or area > w * h * 0.3:
                continue
            
            # Skip very thin or very wide regions
            if aspect_ratio < 0.3 or aspect_ratio > 12:
                continue
            
            # Skip regions that are too close to edges (likely headers/footers)
            margin = 20
            if x < margin or y < margin or x + width > w - margin:
                continue
            
            # Extract region for content analysis
            region_img = image[y:y+height, x:x+width]
            
            if self._is_likely_question_region(region_img):
                filtered.append((x, y, width, height))
        
        return filtered
    
    def _is_likely_question_region(self, region: np.ndarray) -> bool:
        """Determine if a region likely contains a question (not noise)."""
        if region.size == 0:
            return False
        
        # Convert to grayscale
        if len(region.shape) == 3:
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        else:
            gray = region
        
        h, w = gray.shape
        
        # Calculate text density
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        text_pixels = np.sum(binary == 0)
        total_pixels = binary.size
        text_density = text_pixels / total_pixels
        
        # Filter by text density (should have reasonable amount of text)
        if text_density < 0.05 or text_density > 0.7:
            return False
        
        # Check for text distribution (text should be spread across the region)
        # Divide region into grid and check text distribution
        grid_rows, grid_cols = 3, 3
        cell_h, cell_w = h // grid_rows, w // grid_cols
        
        text_cells = 0
        for i in range(grid_rows):
            for j in range(grid_cols):
                y1, y2 = i * cell_h, (i + 1) * cell_h
                x1, x2 = j * cell_w, (j + 1) * cell_w
                
                if y2 <= h and x2 <= w:
                    cell = binary[y1:y2, x1:x2]
                    cell_text_density = np.sum(cell == 0) / cell.size
                    
                    if cell_text_density > 0.1:  # Cell has significant text
                        text_cells += 1
        
        # Require text in at least 2 cells (distributed text)
        if text_cells < 2:
            return False
        
        # Check for horizontal text lines (questions usually have horizontal text)
        horizontal_projection = np.sum(binary == 0, axis=1)
        text_lines = np.sum(horizontal_projection > w * 0.1)  # Lines with significant text
        
        # Should have at least 2 text lines for a question
        if text_lines < 2:
            return False
        
        return True
    
    def _detect_text_regions_morphology(self, image: np.ndarray, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect text regions using morphological operations."""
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
            
            # Filter by size and aspect ratio for answer regions
            if (area > 3000 and  # Minimum area
                w_box > 80 and h_box > 30 and  # Minimum dimensions
                w_box < w * 0.7 and h_box < h * 0.25 and  # Maximum dimensions
                w_box / h_box > 0.5):  # Aspect ratio filter
                text_regions.append((x, y, w_box, h_box))
        
        return text_regions
    
    def _detect_answer_boxes_contours(self, image: np.ndarray, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect answer boxes using contour detection."""
        # Apply threshold to get binary image
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        h, w = image.shape[:2]
        min_area = 2000  # Minimum area for answer boxes
        max_area = (w * h) // 6  # Maximum area
        
        answer_boxes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area < area < max_area:
                x, y, w_box, h_box = cv2.boundingRect(contour)
                aspect_ratio = w_box / h_box
                # Filter by aspect ratio (answer boxes shouldn't be too thin or too wide)
                if 0.3 < aspect_ratio < 8.0 and w_box > 60 and h_box > 25:
                    answer_boxes.append((x, y, w_box, h_box))
        
        return answer_boxes
    
    def _detect_regions_edge_based(self, image: np.ndarray, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect regions using edge detection and line analysis."""
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply Canny edge detection
        edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
        
        # Detect horizontal and vertical lines using HoughLinesP
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=100, maxLineGap=10)
        
        if lines is None:
            return []
        
        h, w = image.shape[:2]
        
        # Separate horizontal and vertical lines
        horizontal_lines = []
        vertical_lines = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Calculate angle
            if x2 - x1 != 0:
                angle = abs(np.arctan((y2 - y1) / (x2 - x1)) * 180 / np.pi)
            else:
                angle = 90
            
            if angle < 10:  # Horizontal line
                horizontal_lines.append((min(x1, x2), max(x1, x2), (y1 + y2) // 2))
            elif angle > 80:  # Vertical line
                vertical_lines.append((min(y1, y2), max(y1, y2), (x1 + x2) // 2))
        
        # Create regions from line intersections
        regions = []
        
        # Sort lines
        horizontal_lines.sort(key=lambda x: x[2])  # Sort by y-coordinate
        vertical_lines.sort(key=lambda x: x[2])    # Sort by x-coordinate
        
        # Create grid from lines
        if len(horizontal_lines) >= 2 and len(vertical_lines) >= 2:
            for i in range(len(horizontal_lines) - 1):
                for j in range(len(vertical_lines) - 1):
                    y1 = horizontal_lines[i][2]
                    y2 = horizontal_lines[i + 1][2]
                    x1 = vertical_lines[j][2]
                    x2 = vertical_lines[j + 1][2]
                    
                    # Check if region is reasonable size
                    if (x2 - x1) > 50 and (y2 - y1) > 30 and (x2 - x1) < w * 0.8 and (y2 - y1) < h * 0.3:
                        regions.append((x1, y1, x2 - x1, y2 - y1))
        
        return regions
    
    def _detect_grid_based_intelligent(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Intelligent grid-based detection based on image analysis."""
        h, w = image.shape[:2]
        
        # Analyze the image to determine likely grid structure
        # For typical question papers, assume questions are arranged vertically
        # with some horizontal spacing for multiple choice or short answers
        
        # Estimate number of questions based on image height
        estimated_questions = max(5, min(15, h // 150))  # Assume ~150px per question
        
        # Create regions with some overlap and padding
        regions = []
        margin_x = w // 20  # 5% margin on sides
        margin_y = h // 30  # Small margin on top/bottom
        
        region_height = (h - 2 * margin_y) // estimated_questions
        region_width = w - 2 * margin_x
        
        for i in range(estimated_questions):
            y = margin_y + i * region_height
            x = margin_x
            
            # Add some overlap between regions
            if i > 0:
                y -= region_height // 10  # 10% overlap
            
            # Adjust height for last region
            if i == estimated_questions - 1:
                region_height = h - margin_y - y
            
            regions.append((x, y, region_width, region_height))
        
        return regions
    
    def _remove_overlapping_regions(self, regions: List[Tuple[int, int, int, int]], 
                                  overlap_threshold: float = 0.5) -> List[Tuple[int, int, int, int]]:
        """Remove overlapping regions based on IoU threshold."""
        if len(regions) <= 1:
            return regions
        
        def calculate_iou(box1, box2):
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
        
        # Sort by area (keep larger regions)
        regions_with_area = [(r, r[2] * r[3]) for r in regions]
        regions_with_area.sort(key=lambda x: x[1], reverse=True)
        
        filtered_regions = []
        for region, area in regions_with_area:
            # Check if this region overlaps significantly with any already selected region
            keep_region = True
            for existing_region in filtered_regions:
                if calculate_iou(region, existing_region) > overlap_threshold:
                    keep_region = False
                    break
            
            if keep_region:
                filtered_regions.append(region)
        
        return filtered_regions
    
    def _regions_overlap(self, bbox1: List[int], bbox2: List[int], threshold: float = 0.3) -> bool:
        """Check if two bounding boxes overlap significantly."""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)
        
        if xi2 <= xi1 or yi2 <= yi1:
            return False
        
        intersection = (xi2 - xi1) * (yi2 - yi1)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        
        # Calculate IoU
        union = area1 + area2 - intersection
        iou = intersection / union if union > 0 else 0
        
        return iou > threshold    

    def extract_text(self, detected_regions: List[Dict]) -> Dict[str, str]:
        """
        Extract text from cropped answer regions using PARSeq OCR.
        
        Args:
            detected_regions: List of detected regions with cropped images
            
        Returns:
            Dictionary mapping question IDs to extracted text
        """
        print("Extracting text from detected regions...")
        
        extracted_answers = {}
        
        if self.ocr_model is None or self.ocr_processor is None:
            print("Warning: OCR model not available, using mock text extraction")
            # Mock text extraction for demonstration
            mock_answers = [
                "The capital of France is Paris",
                "Photosynthesis is the process by which plants make food",
                "The formula for water is H2O",
                "Shakespeare wrote Romeo and Juliet",
                "The speed of light is 299,792,458 m/s",
                "DNA stands for Deoxyribonucleic acid"
            ]
            
            for i, region in enumerate(detected_regions):
                if i < len(mock_answers):
                    extracted_answers[region['region_id']] = mock_answers[i]
                else:
                    extracted_answers[region['region_id']] = f"Mock answer for {region['region_id']}"
            
            return extracted_answers
        
        for region in detected_regions:
            try:
                # Convert OpenCV image to PIL Image
                if 'cropped_image' in region:
                    # Convert BGR to RGB
                    rgb_image = cv2.cvtColor(region['cropped_image'], cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(rgb_image)
                else:
                    # Load from saved path
                    pil_image = Image.open(region['cropped_image_path'])
                
                # Process image with OCR model
                inputs = self.ocr_processor(pil_image, return_tensors="pt").to(self.device)
                
                # Generate text
                with torch.no_grad():
                    generated_ids = self.ocr_model.generate(**inputs, max_length=100)
                    extracted_text = self.ocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                
                extracted_answers[region['region_id']] = extracted_text.strip()
                print(f"✓ {region['region_id']}: {extracted_text[:50]}...")
                
            except Exception as e:
                print(f"Error extracting text from {region['region_id']}: {e}")
                extracted_answers[region['region_id']] = ""
        
        return extracted_answers
    
    def evaluate_answers(self, 
                        extracted_answers: Dict[str, str], 
                        model_answers: Dict[str, str],
                        similarity_thresholds: Dict[str, float] = None) -> Dict[str, Dict]:
        """
        Evaluate extracted answers against model answers using semantic similarity.
        
        Args:
            extracted_answers: Dictionary of extracted text per question
            model_answers: Dictionary of correct answers per question
            similarity_thresholds: Custom thresholds for marking
            
        Returns:
            Dictionary with evaluation results per question
        """
        print("Evaluating answers using semantic similarity...")
        
        if similarity_thresholds is None:
            similarity_thresholds = {
                'full_marks': 0.85,
                'partial_marks': 0.65,
                'low_marks': 0.45
            }
        
        if self.similarity_model is None:
            print("Warning: Similarity model not available, using mock evaluation")
            # Mock evaluation for demonstration
            results = {}
            for q_id in extracted_answers:
                mock_similarity = np.random.uniform(0.5, 0.95)
                if mock_similarity >= similarity_thresholds['full_marks']:
                    marks = 5
                elif mock_similarity >= similarity_thresholds['partial_marks']:
                    marks = 3
                elif mock_similarity >= similarity_thresholds['low_marks']:
                    marks = 1
                else:
                    marks = 0
                
                results[q_id] = {
                    'predicted_answer': extracted_answers[q_id],
                    'model_answer': model_answers.get(q_id, "No model answer provided"),
                    'similarity': round(mock_similarity, 3),
                    'marks': marks
                }
            return results
        
        results = {}
        
        for q_id in extracted_answers:
            predicted_answer = extracted_answers[q_id]
            model_answer = model_answers.get(q_id, "")
            
            if not predicted_answer or not model_answer:
                results[q_id] = {
                    'predicted_answer': predicted_answer,
                    'model_answer': model_answer,
                    'similarity': 0.0,
                    'marks': 0
                }
                continue
            
            try:
                # Encode both answers
                predicted_embedding = self.similarity_model.encode([predicted_answer])
                model_embedding = self.similarity_model.encode([model_answer])
                
                # Calculate cosine similarity
                similarity = cosine_similarity(predicted_embedding, model_embedding)[0][0]
                
                # Assign marks based on similarity thresholds
                if similarity >= similarity_thresholds['full_marks']:
                    marks = 5  # Full marks
                elif similarity >= similarity_thresholds['partial_marks']:
                    marks = 3  # Partial marks
                elif similarity >= similarity_thresholds['low_marks']:
                    marks = 1  # Low marks
                else:
                    marks = 0  # No marks
                
                results[q_id] = {
                    'predicted_answer': predicted_answer,
                    'model_answer': model_answer,
                    'similarity': round(float(similarity), 3),
                    'marks': marks
                }
                
                print(f"✓ {q_id}: Similarity = {similarity:.3f}, Marks = {marks}")
                
            except Exception as e:
                print(f"Error evaluating {q_id}: {e}")
                results[q_id] = {
                    'predicted_answer': predicted_answer,
                    'model_answer': model_answer,
                    'similarity': 0.0,
                    'marks': 0
                }
        
        return results
    
    def save_results(self, results: Dict[str, Dict], output_path: str, format: str = 'json'):
        """
        Save evaluation results to file.
        
        Args:
            results: Evaluation results dictionary
            output_path: Path to save results
            format: Output format ('json' or 'csv')
        """
        print(f"Saving results to: {output_path}")
        
        if format.lower() == 'json':
            # Add total marks calculation
            total_marks = sum(result['marks'] for result in results.values())
            max_marks = len(results) * 5  # Assuming 5 marks per question
            
            output_data = {
                'results': results,
                'summary': {
                    'total_marks': total_marks,
                    'max_marks': max_marks,
                    'percentage': round((total_marks / max_marks) * 100, 2) if max_marks > 0 else 0
                }
            }
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        elif format.lower() == 'csv':
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['Question_ID', 'Predicted_Answer', 'Model_Answer', 'Similarity', 'Marks'])
                
                for q_id, result in results.items():
                    writer.writerow([
                        q_id,
                        result['predicted_answer'],
                        result['model_answer'],
                        result['similarity'],
                        result['marks']
                    ])
        
        print(f"✓ Results saved successfully")
    
    def run_pipeline(self, 
                    image_path: str, 
                    model_answers_path: str,
                    output_dir: str = "output") -> Dict[str, Dict]:
        """
        Run the complete exam correction pipeline.
        
        Args:
            image_path: Path to the exam paper image
            model_answers_path: Path to model answers (JSON or CSV)
            output_dir: Directory to save all outputs
            
        Returns:
            Complete evaluation results
        """
        print("=" * 60)
        print("AUTOMATIC EXAM CORRECTION PIPELINE")
        print("=" * 60)
        
        # Create output directory
        Path(output_dir).mkdir(exist_ok=True)
        
        # Step 1: Layout Detection
        print("\n1. LAYOUT DETECTION")
        print("-" * 30)
        regions_dir = os.path.join(output_dir, "detected_regions")
        detected_regions = self.detect_layout(image_path, regions_dir)
        
        # Step 2: Text Extraction
        print("\n2. TEXT EXTRACTION")
        print("-" * 30)
        extracted_answers = self.extract_text(detected_regions)
        
        # Step 3: Load Model Answers
        print("\n3. LOADING MODEL ANSWERS")
        print("-" * 30)
        model_answers = self._load_model_answers(model_answers_path)
        
        # Step 4: Evaluation
        print("\n4. ANSWER EVALUATION")
        print("-" * 30)
        results = self.evaluate_answers(extracted_answers, model_answers)
        
        # Step 5: Save Results
        print("\n5. SAVING RESULTS")
        print("-" * 30)
        json_path = os.path.join(output_dir, "correction_results.json")
        csv_path = os.path.join(output_dir, "correction_results.csv")
        
        self.save_results(results, json_path, 'json')
        self.save_results(results, csv_path, 'csv')
        
        # Print summary
        total_marks = sum(result['marks'] for result in results.values())
        max_marks = len(results) * 5
        percentage = (total_marks / max_marks) * 100 if max_marks > 0 else 0
        
        print("\n" + "=" * 60)
        print("CORRECTION SUMMARY")
        print("=" * 60)
        print(f"Total Questions: {len(results)}")
        print(f"Total Marks: {total_marks}/{max_marks}")
        print(f"Percentage: {percentage:.2f}%")
        print("=" * 60)
        
        return results
    
    def _load_model_answers(self, file_path: str) -> Dict[str, str]:
        """Load model answers from JSON or CSV file."""
        print(f"Loading model answers from: {file_path}")
        
        if not os.path.exists(file_path):
            print(f"Warning: Model answers file not found: {file_path}")
            print("Using default model answers for demonstration")
            return {
                'Q1': 'Paris is the capital city of France',
                'Q2': 'Photosynthesis is the process by which plants convert sunlight into energy',
                'Q3': 'Water has the chemical formula H2O',
                'Q4': 'William Shakespeare wrote the play Romeo and Juliet',
                'Q5': 'The speed of light in vacuum is approximately 299,792,458 meters per second',
                'Q6': 'DNA stands for Deoxyribonucleic acid, the molecule that carries genetic information'
            }
        
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.json':
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
                else:
                    raise ValueError("JSON file should contain a dictionary of question_id: answer pairs")
        
        elif file_ext == '.csv':
            model_answers = {}
            with open(file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Assume CSV has columns: question_id, answer
                    q_id = row.get('question_id') or row.get('Question_ID') or row.get('id')
                    answer = row.get('answer') or row.get('Answer') or row.get('model_answer')
                    if q_id and answer:
                        model_answers[q_id] = answer
            return model_answers
        
        else:
            raise ValueError(f"Unsupported file format: {file_ext}. Use .json or .csv")


def create_sample_data():
    """Create sample model answers and a mock exam image for testing."""
    print("Creating sample data for testing...")
    
    # Create sample model answers
    model_answers = {
        'Q1': 'Paris is the capital city of France',
        'Q2': 'Photosynthesis is the process by which plants convert sunlight into energy',
        'Q3': 'Water has the chemical formula H2O',
        'Q4': 'William Shakespeare wrote the play Romeo and Juliet',
        'Q5': 'The speed of light in vacuum is approximately 299,792,458 meters per second',
        'Q6': 'DNA stands for Deoxyribonucleic acid, the molecule that carries genetic information'
    }
    
    # Save model answers as JSON
    with open('model_answers.json', 'w', encoding='utf-8') as f:
        json.dump(model_answers, f, indent=2, ensure_ascii=False)
    
    # Create a mock exam image (white background with text regions)
    img_height, img_width = 800, 600
    mock_image = np.ones((img_height, img_width, 3), dtype=np.uint8) * 255
    
    # Add some mock text regions (rectangles)
    regions = [
        (50, 50, 250, 150),    # Q1
        (300, 50, 500, 150),   # Q2
        (50, 200, 250, 300),   # Q3
        (300, 200, 500, 300),  # Q4
        (50, 350, 250, 450),   # Q5
        (300, 350, 500, 450),  # Q6
    ]
    
    for i, (x1, y1, x2, y2) in enumerate(regions):
        cv2.rectangle(mock_image, (x1, y1), (x2, y2), (200, 200, 200), 2)
        cv2.putText(mock_image, f'Q{i+1}', (x1+10, y1+30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(mock_image, 'Answer area', (x1+10, y1+60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
    
    cv2.imwrite('sample_exam_paper.jpg', mock_image)
    print("✓ Created sample_exam_paper.jpg")
    print("✓ Created model_answers.json")


if __name__ == "__main__":
    # Create sample data for testing
    create_sample_data()
    
    # Initialize the pipeline
    print("\nInitializing Exam Correction Pipeline...")
    pipeline = ExamCorrectionPipeline()
    
    # Run the complete pipeline
    try:
        results = pipeline.run_pipeline(
            image_path="sample_exam_paper.jpg",
            model_answers_path="model_answers.json",
            output_dir="correction_output"
        )
        
        print("\n✓ Pipeline completed successfully!")
        print("Check the 'correction_output' directory for results.")
        
    except Exception as e:
        print(f"\nError running pipeline: {e}")
        print("Make sure all required libraries are installed:")
        print("pip install ultralytics transformers torch sentence-transformers opencv-python pillow scikit-learn")