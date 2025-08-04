# Exercise Analysis System

## Project Overview

An AI-powered fitness application that analyzes workout videos to automatically count repetitions and evaluate exercise form for squats and pushups. The system uses computer vision and pose estimation techniques to provide detailed biomechanical analysis and generate comprehensive reports.

### Key Features
- **Automated Exercise Detection**: Identifies and counts squats and pushups in video footage
- **Form Quality Assessment**: Evaluates exercise technique using joint angle analysis
- **Real-time Processing**: Processes videos frame-by-frame with pose estimation
- **Comprehensive Reporting**: Generates CSV, JSON, and PDF reports with detailed analytics
- **REST API Interface**: Easy integration with web and mobile applications
- **Docker Support**: Containerized deployment for consistent environments

### Architecture
The system is built with a modular architecture:
- **API Layer**: Flask REST API for video upload and analysis
- **Analysis Engine**: Core algorithms for exercise detection and form evaluation
- **Pose Estimation**: Computer vision pipeline for human pose detection
- **Reporting System**: Multi-format report generation with visualizations

## Setup and Installation Instructions

### Option 1: Virtual Environment Setup

#### Prerequisites
- Python 3.10 or higher
- pip package manager
- Git (optional, for cloning)

#### Step-by-Step Installation

1. **Clone or download the project**:
```bash
git clone <repository-url>
cd "SEE Task"
```

2. **Create a virtual environment**:
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

3. **Install dependencies**:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

4. **Verify installation**:
```bash
python -c "import cv2, flask, numpy; print('All dependencies installed successfully')"
```

5. **Run the application**:
```bash
python api/app.py
```

The API will be available at `http://localhost:5000`

#### Virtual Environment Management
```bash
# Activate environment (Windows)
venv\Scripts\activate

# Activate environment (macOS/Linux)  
source venv/bin/activate

# Deactivate environment
deactivate

# Install new packages
pip install <package-name>
pip freeze > requirements.txt
```

### Option 2: Docker Setup

#### Prerequisites
- Docker Desktop installed and running
- At least 4GB available RAM
- 2GB free disk space

#### Step-by-Step Docker Installation

1. **Build the Docker image**:
```bash
docker build -t exercise-analyzer .
```

2. **Run the container**:
```bash
# Basic run
docker run -p 5000:5000 exercise-analyzer

# Run with volume mounting for persistent reports
docker run -p 5000:5000 -v $(pwd)/reports:/app/reports exercise-analyzer

# Run in detached mode
docker run -d -p 5000:5000 --name exercise-app exercise-analyzer
```

3. **Verify the container is running**:
```bash
docker ps
curl http://localhost:5000/health
```

#### Docker Management Commands
```bash
# View running containers
docker ps

# Stop the container
docker stop exercise-app

# Remove the container
docker rm exercise-app

# View logs
docker logs exercise-app

# Access container shell
docker exec -it exercise-app /bin/bash
```

## API Usage Examples with curl

### Health Check
Check if the service is running:
```bash
curl -X GET http://localhost:5000/health
```

**Expected Response:**
```json
{
  "status": "healthy",
  "service": "exercise_analyzer"
}
```

### Video Analysis
Upload and analyze a workout video:

#### Basic Video Upload
```bash
curl -X POST \
  -F "video=@path/to/your/workout_video.mp4" \
  http://localhost:5000/analyze
```

#### With Verbose Output
```bash
curl -X POST \
  -F "video=@workout_video.mp4" \
  -H "Content-Type: multipart/form-data" \
  -v \
  http://localhost:5000/analyze
```

#### Save Response to File
```bash
curl -X POST \
  -F "video=@workout_video.mp4" \
  -o analysis_result.json \
  http://localhost:5000/analyze
```

#### Example with Different Video Formats
```bash
# MP4 file
curl -X POST -F "video=@squats.mp4" http://localhost:5000/analyze

# AVI file  
curl -X POST -F "video=@pushups.avi" http://localhost:5000/analyze

# MOV file
curl -X POST -F "video=@workout.mov" http://localhost:5000/analyze
```

### Response Examples

#### Successful Analysis Response
```json
{
  "video_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "video_info": {
    "total_frames": 1800,
    "fps": 30.0,
    "duration_seconds": 60.0,
    "frames_analyzed": 1795,
    "frames_failed": 5
  },
  "summary": {
    "squats": {
      "total_reps": 15,
      "good_form_reps": 12,
      "common_issues": ["INSUFFICIENT_DEPTH"]
    },
    "pushups": {
      "total_reps": 8,
      "good_form_reps": 7,
      "common_issues": []
    }
  },
  "frame_data": [
    {
      "frame_index": 0,
      "exercise": "squat",
      "rep_id": 0,
      "is_form_ok": true,
      "angles": {
        "left_knee": 165.2,
        "right_knee": 167.8,
        "avg_knee": 166.5
      },
      "hip_height": 0.65,
      "in_movement": false
    }
  ]
}
```

#### Error Response Examples
```json
// No file provided
{
  "error": "No video file provided"
}

// Invalid file type
{
  "error": "Unsupported file type. Allowed types: .mp4, .avi, .mov, .mkv, .wmv"
}

// File too large
{
  "error": "File too large. Maximum size is 100MB"
}
```

### Advanced curl Examples

#### Upload with Progress Bar
```bash
curl -X POST \
  -F "video=@large_workout.mp4" \
  --progress-bar \
  -o result.json \
  http://localhost:5000/analyze
```

#### Set Custom Headers
```bash
curl -X POST \
  -F "video=@workout.mp4" \
  -H "User-Agent: FitnessApp/1.0" \
  -H "Accept: application/json" \
  http://localhost:5000/analyze
```

#### Timeout Configuration
```bash
curl -X POST \
  -F "video=@workout.mp4" \
  --max-time 300 \
  --connect-timeout 10 \
  http://localhost:5000/analyze
```

## Brief Explanation of the System

### How It Works

1. **Video Upload**: Users upload workout videos through the REST API
2. **Frame Processing**: The system processes video frame-by-frame using OpenCV
3. **Pose Detection**: Each frame is analyzed to extract 33 human pose keypoints
4. **Movement Analysis**: Joint angles and body positions are calculated from keypoints
5. **Exercise Recognition**: Algorithms detect squat and pushup movements based on biomechanical patterns
6. **Form Evaluation**: Exercise technique is assessed using predefined criteria
7. **Report Generation**: Results are compiled into multiple formats (JSON, CSV, PDF)

### Technical Components

#### Pose Estimation Pipeline
- **Input Processing**: Video frames are converted to grayscale for analysis
- **Feature Detection**: ORB (Oriented FAST and Rotated BRIEF) algorithm identifies key features
- **Keypoint Mapping**: Features are mapped to 33 standardized body landmarks
- **Coordinate Normalization**: All coordinates are normalized to [0,1] range for consistency

#### Exercise Detection Algorithms

**Squat Analysis**:
- Monitors hip height changes and knee angle variations
- Detects downward movement (hip lowering, knee flexion)
- Identifies upward movement (hip rising, knee extension)
- Evaluates depth using minimum knee angle (target: <110°)

**Pushup Analysis**:
- Tracks elbow angle changes and body alignment
- Detects lowering phase (elbow flexion)
- Identifies pushing phase (elbow extension)
- Assesses range of motion and form consistency

#### Data Smoothing
- **EMA (Exponential Moving Average)**: Reduces noise in keypoint data
- **Configurable Alpha**: Adjustable smoothing factor (default: 0.3)
- **Temporal Consistency**: Maintains smooth transitions between frames

### Quality Metrics

**Form Assessment Criteria**:
- **Range of Motion**: Adequate movement depth for each exercise
- **Joint Alignment**: Proper biomechanical positioning
- **Movement Control**: Smooth, controlled motion patterns
- **Common Issues Detection**: Identifies specific form problems

**Accuracy Indicators**:
- Total repetitions counted
- Good form repetitions identified
- Form accuracy percentage
- Frame processing success rate

### Output Formats

**JSON Summary**: Overall statistics and exercise counts
**CSV Data**: Frame-by-frame detailed analysis
**PDF Report**: Visual charts and comprehensive analysis summary

### System Limitations

- **Pose Estimation**: Uses basic computer vision (production systems should use MediaPipe)
- **Camera Angles**: Optimized for front-facing views
- **Exercise Types**: Currently supports squats and pushups only
- **Lighting Conditions**: Requires adequate lighting for reliable detection
- **File Size**: Limited to 100MB uploads for performance

### Future Enhancements

- Integration with advanced pose estimation models (MediaPipe, OpenPose)
- Support for additional exercises (lunges, burpees, pull-ups)
- Real-time video streaming analysis
- Mobile application development
- Personalized form coaching recommendations
- 3D biomechanical analysis capabilities
