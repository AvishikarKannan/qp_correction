# Exam Portal System

A complete AI-powered exam correction system with dual portals for exam scanning and administration.

## Features

### Exam Scan Portal
- Upload answer sheet images
- Enter student information
- Real-time AI processing with Gemini 2.0 Flash
- Automatic question type detection (MCQ, Fill-in-blanks, True/False, etc.)
- Instant scoring and feedback

### Admin Portal
- View all student performance records
- Search and filter students
- Performance statistics dashboard
- Grade distribution analysis
- Export capabilities

## System Architecture

### Frontend
- **Black & Violet Theme**: Professional dark interface
- **Responsive Design**: Works on desktop and mobile
- **Real-time Updates**: Live progress tracking
- **Dual Portal System**: Separate interfaces for scanning and administration

### Backend
- **Flask API Server**: Handles file uploads and processing
- **Gemini AI Integration**: Autonomous exam correction
- **JSON Storage**: Persistent result storage
- **CORS Enabled**: Cross-origin resource sharing

### AI Processing
- **Autonomous Correction**: No answer keys required
- **Multi-format Support**: Handles various question types
- **Intelligent Scoring**: Partial credit and detailed feedback
- **Image Analysis**: Advanced OCR and pattern recognition

## Installation & Setup

### Prerequisites
```bash
pip install flask flask-cors google-generativeai pillow
```

### API Key Setup
1. Get your Gemini API key from: https://aistudio.google.com/app/apikey
2. Create a `.env` file:
```
GEMINI_API_KEY=your-api-key-here
```

### Quick Start
```bash
python start_exam_portal.py
```

This will:
1. Check your API key setup
2. Start the Flask API server
3. Open the portal in your browser
4. System available at: http://localhost:5000

## Usage Guide

### For Exam Scanning
1. Navigate to "Exam Scan Portal"
2. Upload an answer sheet image
3. Enter student details:
   - Student Name (required)
   - Student ID (required)
   - Exam Name (optional)
   - Exam Date (optional)
4. Click "Start AI Analysis"
5. Wait for processing completion
6. View results in Admin Portal

### For Administration
1. Navigate to "Admin Portal"
2. View performance statistics
3. Search/filter student records
4. Click "View Details" for individual analysis
5. Use filters for performance levels:
   - Excellent (90%+)
   - Good (75-89%)
   - Average (60-74%)
   - Poor (<60%)

## File Structure

```
exam-portal/
├── exam_portal_system.html     # Main frontend interface
├── exam_api_server.py          # Flask API backend
├── start_exam_portal.py        # System startup script
├── .env                        # API key configuration
├── uploads/                    # Temporary file storage
├── results/                    # Processed results storage
└── README.md                   # This file
```

## API Endpoints

### POST /api/upload
Upload and process answer sheet
- **Body**: FormData with file and student info
- **Response**: Processing results with scores

### GET /api/results
List all processed exams
- **Response**: Array of student records

### GET /api/results/{id}
Get detailed results for specific exam
- **Response**: Complete analysis data

### DELETE /api/results/{id}
Delete exam record
- **Response**: Success confirmation

### GET /api/health
System health check
- **Response**: Server status and readiness

## Data Format

### Student Record
```json
{
  "id": "unique-id",
  "student_name": "John Doe",
  "student_id": "STU001",
  "exam_name": "Math Quiz",
  "exam_date": "2025-10-28",
  "score": 85.5,
  "total_questions": 20,
  "correct_answers": 17,
  "processed_at": "2025-10-28T10:30:00"
}
```

### Question Analysis
```json
{
  "question_number": 1,
  "question_type": "Multiple Choice",
  "question_text": "What is 2+2?",
  "student_answer": "A",
  "correct_answer": "A (4)",
  "marks_awarded": 1,
  "max_marks": 1,
  "is_correct": true,
  "feedback": "Correct answer"
}
```

## Supported Question Types

1. **Multiple Choice Questions (MCQ)**
   - Detects filled circles/boxes
   - Handles A/B/C/D options
   - Identifies multiple selections

2. **Fill in the Blanks**
   - Reads handwritten text
   - Partial credit scoring
   - Context-aware evaluation

3. **True/False Questions**
   - Binary choice detection
   - Clear marking identification

4. **Matching Questions**
   - Pattern recognition
   - Relationship mapping

5. **Short Answer Questions**
   - Text analysis
   - Keyword matching
   - Contextual understanding

## Performance Metrics

### Grading Scale
- **A+ (95-100%)**: Excellent
- **A (90-94%)**: Excellent  
- **B+ (85-89%)**: Good
- **B (80-84%)**: Good
- **C+ (75-79%)**: Good
- **C (70-74%)**: Average
- **D (60-69%)**: Average
- **F (<60%)**: Poor

### Statistics Tracked
- Total students processed
- Average class performance
- Highest individual score
- Completion rates
- Question type accuracy

## Security Features

- **File Validation**: Image format verification
- **Input Sanitization**: XSS protection
- **CORS Configuration**: Controlled access
- **Temporary Storage**: Auto-cleanup of uploads
- **Error Handling**: Graceful failure management

## Troubleshooting

### Common Issues

1. **API Key Error**
   - Ensure GEMINI_API_KEY is set in .env file
   - Verify key is valid and active

2. **File Upload Fails**
   - Check image format (JPG, PNG supported)
   - Ensure file size is reasonable (<10MB)

3. **Processing Errors**
   - Verify image quality and clarity
   - Check internet connection for API calls

4. **Port Already in Use**
   - Change port in exam_api_server.py
   - Kill existing processes on port 5000

### Debug Mode
```bash
# Enable debug logging
export FLASK_DEBUG=1
python exam_api_server.py
```

## Future Enhancements

- **Database Integration**: PostgreSQL/MySQL support
- **User Authentication**: Login system
- **Batch Processing**: Multiple sheets at once
- **Export Features**: PDF reports, CSV exports
- **Analytics Dashboard**: Advanced statistics
- **Mobile App**: Native mobile interface
- **Cloud Deployment**: AWS/Azure hosting

## Support

For issues and questions:
1. Check the troubleshooting section
2. Verify API key configuration
3. Ensure all dependencies are installed
4. Check system requirements

## License

This project is for educational and internal use. Ensure compliance with your institution's policies regarding AI-assisted grading.