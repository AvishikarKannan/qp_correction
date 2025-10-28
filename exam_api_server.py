#!/usr/bin/env python3
"""
API Server for Exam Portal System
Handles file uploads and Gemini AI processing
"""

import os
import json
import base64
import uuid
from datetime import datetime
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import google.generativeai as genai
from PIL import Image
import io

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
Path(UPLOAD_FOLDER).mkdir(exist_ok=True)
Path(RESULTS_FOLDER).mkdir(exist_ok=True)

class ExamProcessor:
    def __init__(self):
        """Initialize Gemini API client."""
        
        # Load API key from environment
        self.load_env_file()
        api_key = os.getenv('GEMINI_API_KEY')
        
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        
        # Configure Gemini
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash-exp')
        
        print("Gemini API initialized successfully")
    
    def load_env_file(self):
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
            except Exception as e:
                print(f"Error loading .env file: {e}")
    
    def process_answer_sheet(self, image_path, student_info):
        """Process answer sheet using Gemini AI."""
        
        try:
            # Load image
            image = Image.open(image_path)
            
            # Create processing prompt
            prompt = self._create_processing_prompt()
            
            # Send to Gemini
            response = self.model.generate_content([prompt, image])
            
            # Parse response
            results = self._parse_response(response.text)
            
            if "error" in results:
                return {"success": False, "error": results["error"]}
            
            # Add student info to results
            results["student_info"] = student_info
            results["processed_at"] = datetime.now().isoformat()
            
            # Save results
            result_id = str(uuid.uuid4())
            result_file = Path(RESULTS_FOLDER) / f"{result_id}.json"
            
            with open(result_file, 'w') as f:
                json.dump(results, f, indent=2)
            
            return {
                "success": True,
                "result_id": result_id,
                "results": results
            }
            
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _create_processing_prompt(self):
        """Create processing prompt for Gemini."""
        
        return """
You are an expert exam corrector. Analyze this answer sheet image and provide detailed correction results.

TASK:
1. Identify all questions in the image
2. Determine question types (Multiple Choice, Fill in blanks, True/False, etc.)
3. Extract student answers (marked options, written text, etc.)
4. Use your knowledge to determine correct answers
5. Calculate scores and provide feedback

OUTPUT FORMAT - Return ONLY valid JSON:
{
  "questions": [
    {
      "question_number": 1,
      "question_type": "Multiple Choice",
      "question_text": "Question content...",
      "student_answer": "A",
      "correct_answer": "A",
      "marks_awarded": 1,
      "max_marks": 1,
      "is_correct": true,
      "feedback": "Correct answer"
    }
  ],
  "summary": {
    "total_questions": 10,
    "correct_answers": 8,
    "total_marks": 8,
    "max_marks": 10,
    "percentage": 80.0,
    "grade": "B+"
  }
}

INSTRUCTIONS:
- Be thorough in analyzing the image
- Look for filled circles, checkmarks, written text
- Give partial credit where appropriate
- Provide constructive feedback
- Return ONLY the JSON response
"""
    
    def _parse_response(self, response_text):
        """Parse Gemini response."""
        
        try:
            # Clean response
            response_text = response_text.strip()
            
            # Remove markdown if present
            if response_text.startswith('```json'):
                response_text = response_text[7:]
            if response_text.startswith('```'):
                response_text = response_text[3:]
            if response_text.endswith('```'):
                response_text = response_text[:-3]
            
            # Find JSON
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            
            if start_idx != -1 and end_idx != -1:
                json_str = response_text[start_idx:end_idx]
                return json.loads(json_str)
            else:
                return {"error": "Could not find JSON in response"}
                
        except json.JSONDecodeError as e:
            return {"error": f"JSON parsing error: {e}"}

# Initialize processor
try:
    processor = ExamProcessor()
except Exception as e:
    print(f"Failed to initialize processor: {e}")
    processor = None

@app.route('/')
def index():
    """Serve the main portal page."""
    return send_from_directory('.', 'exam_portal_system.html')

@app.route('/api/upload', methods=['POST'])
def upload_answer_sheet():
    """Handle answer sheet upload and processing."""
    
    if not processor:
        return jsonify({"success": False, "error": "Processor not initialized"}), 500
    
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({"success": False, "error": "No file uploaded"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"success": False, "error": "No file selected"}), 400
        
        # Get student information
        student_info = {
            "name": request.form.get('studentName', ''),
            "student_id": request.form.get('studentId', ''),
            "exam_name": request.form.get('examName', 'General Exam'),
            "exam_date": request.form.get('examDate', datetime.now().strftime('%Y-%m-%d'))
        }
        
        # Validate required fields
        if not student_info["name"] or not student_info["student_id"]:
            return jsonify({"success": False, "error": "Student name and ID are required"}), 400
        
        # Save uploaded file
        file_id = str(uuid.uuid4())
        file_extension = Path(file.filename).suffix
        filename = f"{file_id}{file_extension}"
        file_path = Path(UPLOAD_FOLDER) / filename
        
        file.save(file_path)
        
        # Process with Gemini
        result = processor.process_answer_sheet(file_path, student_info)
        
        # Clean up uploaded file
        try:
            os.remove(file_path)
        except:
            pass
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/results/<result_id>')
def get_results(result_id):
    """Get processing results by ID."""
    
    try:
        result_file = Path(RESULTS_FOLDER) / f"{result_id}.json"
        
        if not result_file.exists():
            return jsonify({"success": False, "error": "Results not found"}), 404
        
        with open(result_file, 'r') as f:
            results = json.load(f)
        
        return jsonify({"success": True, "results": results})
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/results')
def list_results():
    """List all processing results."""
    
    try:
        results = []
        
        for result_file in Path(RESULTS_FOLDER).glob('*.json'):
            try:
                with open(result_file, 'r') as f:
                    data = json.load(f)
                
                # Extract summary info
                summary = {
                    "id": result_file.stem,
                    "student_name": data.get("student_info", {}).get("name", "Unknown"),
                    "student_id": data.get("student_info", {}).get("student_id", "Unknown"),
                    "exam_name": data.get("student_info", {}).get("exam_name", "Unknown"),
                    "exam_date": data.get("student_info", {}).get("exam_date", "Unknown"),
                    "processed_at": data.get("processed_at", "Unknown"),
                    "score": data.get("summary", {}).get("percentage", 0),
                    "total_questions": data.get("summary", {}).get("total_questions", 0),
                    "correct_answers": data.get("summary", {}).get("correct_answers", 0)
                }
                
                results.append(summary)
                
            except Exception as e:
                print(f"Error reading {result_file}: {e}")
                continue
        
        # Sort by processed date (newest first)
        results.sort(key=lambda x: x["processed_at"], reverse=True)
        
        return jsonify({"success": True, "results": results})
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/results/<result_id>', methods=['DELETE'])
def delete_results(result_id):
    """Delete processing results."""
    
    try:
        result_file = Path(RESULTS_FOLDER) / f"{result_id}.json"
        
        if not result_file.exists():
            return jsonify({"success": False, "error": "Results not found"}), 404
        
        os.remove(result_file)
        
        return jsonify({"success": True, "message": "Results deleted"})
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/health')
def health_check():
    """Health check endpoint."""
    
    return jsonify({
        "status": "healthy",
        "processor_ready": processor is not None,
        "timestamp": datetime.now().isoformat()
    })

if __name__ == '__main__':
    print("Starting Exam Portal API Server...")
    print("Make sure your GEMINI_API_KEY is set in the .env file")
    
    # Check if processor is ready
    if processor:
        print("Gemini processor ready")
    else:
        print("Warning: Gemini processor not initialized")
    
    app.run(debug=True, host='0.0.0.0', port=5000)