# AI-Powered Exam Portal System

A comprehensive exam management system with autonomous AI correction using Google's Gemini 2.0 Flash API.

## Features

### 🎯 Dual Portal System
- **Exam Scan Portal**: Upload and process answer sheets
- **Admin Portal**: View student performance and analytics

### 🤖 AI-Powered Correction
- Autonomous exam correction (no answer keys needed)
- Supports multiple question types (MCQ, Fill-in-blanks, True/False, etc.)
- Intelligent scoring with partial credit
- Detailed feedback for each question

### 📊 Analytics Dashboard
- Real-time performance statistics
- Student search and filtering
- Grade distribution analysis
- Export-ready data format

### 🎨 Modern Interface
- Professional black & violet theme
- Responsive design for all devices
- Real-time progress tracking
- Intuitive user experience

## Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Setup
1. Get your Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Create a `.env` file:
```
GEMINI_API_KEY=your-api-key-here
```

### Run the System
```bash
python start_exam_portal.py
```

The system will start at `http://localhost:5000`

## System Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Frontend      │    │   Flask API      │    │   Gemini AI     │
│   (HTML/JS)     │◄──►│   Server         │◄──►│   Processing    │
│                 │    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Local Storage │    │   JSON Files     │    │   Image Analysis│
│   (Browser)     │    │   (Results)      │    │   & Correction  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## Usage

### Exam Scanning
1. Navigate to "Exam Scan Portal"
2. Upload answer sheet image
3. Enter student information
4. Click "Start AI Analysis"
5. View results automatically

### Administration
1. Navigate to "Admin Portal"
2. View all student records
3. Use search and filters
4. Analyze performance statistics
5. Export data as needed

## Supported Question Types

- **Multiple Choice (MCQ)**: A/B/C/D options with filled circles/boxes
- **Fill in the Blanks**: Handwritten text recognition
- **True/False**: Binary choice questions
- **Matching**: Pattern and relationship recognition
- **Short Answer**: Text analysis with keyword matching

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Main portal interface |
| POST | `/api/upload` | Process answer sheet |
| GET | `/api/results` | List all results |
| GET | `/api/results/{id}` | Get specific result |
| DELETE | `/api/results/{id}` | Delete result |
| GET | `/api/health` | Health check |

## File Structure

```
exam-portal/
├── exam_portal_system.html     # Main frontend
├── exam_api_server.py          # Flask backend
├── start_exam_portal.py        # Startup script
├── requirements.txt            # Dependencies
├── .env.example               # Environment template
├── .gitignore                 # Git ignore rules
└── README.md                  # This file
```

## Configuration

### Environment Variables
```bash
GEMINI_API_KEY=your-gemini-api-key
FLASK_DEBUG=false
UPLOAD_FOLDER=uploads
RESULTS_FOLDER=results
```

### Performance Settings
- Max file size: 10MB
- Supported formats: JPG, PNG, GIF, BMP
- Processing timeout: 60 seconds
- Concurrent uploads: 5

## Deployment

### Local Development
```bash
python start_exam_portal.py
```

### Production (with Gunicorn)
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 exam_api_server:app
```

### Docker Deployment
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["python", "start_exam_portal.py"]
```

## Security Considerations

- API key stored in environment variables
- File upload validation and sanitization
- CORS configuration for cross-origin requests
- Input validation and error handling
- Temporary file cleanup

## Performance Metrics

### Grading Scale
- **Excellent (90%+)**: A/A+
- **Good (75-89%)**: B/B+/C+
- **Average (60-74%)**: C/D
- **Poor (<60%)**: F

### Processing Speed
- Average processing time: 5-15 seconds
- Concurrent request handling: Up to 5 simultaneous
- Image preprocessing: <2 seconds
- AI analysis: 3-10 seconds

## Troubleshooting

### Common Issues

1. **API Key Error**
   - Verify GEMINI_API_KEY in .env file
   - Check API key validity at Google AI Studio

2. **File Upload Issues**
   - Ensure image format is supported
   - Check file size (<10MB)
   - Verify image quality and clarity

3. **Processing Errors**
   - Check internet connection
   - Verify image contains readable text
   - Ensure proper lighting in scanned image

### Debug Mode
```bash
export FLASK_DEBUG=1
python exam_api_server.py
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Google Gemini AI for autonomous correction capabilities
- Flask framework for the web backend
- Modern web technologies for the frontend interface

## Support

For issues and questions:
- Check the troubleshooting section
- Review the API documentation
- Ensure all dependencies are installed
- Verify environment configuration

---

**Note**: This system is designed for educational and internal use. Ensure compliance with your institution's policies regarding AI-assisted grading.