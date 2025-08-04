from flask import Flask, request, jsonify
import os
import sys
import uuid
import cv2
from werkzeug.utils import secure_filename

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.analyzer import analyze_video
from report.report_generator import generate_report_files

app = Flask(__name__)
REPORT_DIR = "reports"
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB limit as per requirements
ALLOWED_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv'}

os.makedirs(REPORT_DIR, exist_ok=True)

def allowed_file(filename):
    """Check if the file extension is allowed"""
    return '.' in filename and \
           os.path.splitext(filename.lower())[1] in ALLOWED_EXTENSIONS

def validate_video_file(file_path):
    """Validate that the uploaded file is a valid video"""
    try:
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            return False, "Invalid video file or unsupported format"
        
        # Check if video has frames
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            return False, "Video file appears to be empty or corrupted"
            
        return True, "Valid video file"
    except Exception as e:
        return False, f"Error validating video: {str(e)}"

@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        # Check if file is present
        if 'video' not in request.files:
            return jsonify({"error": "No video file provided"}), 400
            
        file = request.files['video']
        if file.filename == '':
            return jsonify({"error": "No video file selected"}), 400

        # Check file size
        if request.content_length and request.content_length > MAX_FILE_SIZE:
            return jsonify({"error": f"File too large. Maximum size is {MAX_FILE_SIZE // (1024*1024)}MB"}), 413

        # Check file extension
        if not allowed_file(file.filename):
            return jsonify({"error": f"Unsupported file type. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

        # Create directories
        video_id = str(uuid.uuid4())
        save_dir = os.path.join(REPORT_DIR, video_id)
        os.makedirs(save_dir, exist_ok=True)

        # Save file with secure filename
        secure_name = secure_filename(file.filename)
        file_extension = os.path.splitext(secure_name)[1]
        video_path = os.path.join(save_dir, f"video{file_extension}")
        file.save(video_path)

        # Validate the saved video file
        is_valid, validation_message = validate_video_file(video_path)
        if not is_valid:
            # Clean up invalid file
            try:
                os.remove(video_path)
                os.rmdir(save_dir)
            except:
                pass
            return jsonify({"error": validation_message}), 400

        # Analyze video
        result = analyze_video(video_path, video_id)
        
        # Generate reports
        generate_report_files(result, save_dir)

        # Clean up video file after processing (optional)
        # os.remove(video_path)

        return jsonify(result)

    except Exception as e:
        # Log the error (in production, use proper logging)
        print(f"Error processing video: {str(e)}")
        return jsonify({"error": "Internal server error occurred during video processing"}), 500

@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "service": "exercise_analyzer"}), 200

@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File too large"}), 413

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
