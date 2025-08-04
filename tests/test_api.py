import requests
import tempfile
import cv2
import numpy as np
import os

def create_test_video(filename, duration_seconds=2, fps=30):
    """Create a simple test video for testing purposes"""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (640, 480))
    
    total_frames = duration_seconds * fps
    for i in range(total_frames):
        # Create a simple frame with changing colors
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :] = [i % 255, (i * 2) % 255, (i * 3) % 255]
        
        # Add some basic shapes to simulate movement
        cv2.circle(frame, (320 + int(50 * np.sin(i * 0.1)), 240), 20, (255, 255, 255), -1)
        out.write(frame)
    
    out.release()

def test_api_analyze():
    """Test the video analysis API endpoint"""
    # Create a temporary test video
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_file:
        test_video_path = temp_file.name
    
    try:
        create_test_video(test_video_path)
        
        # Test the API
        with open(test_video_path, "rb") as f:
            response = requests.post("http://localhost:5000/analyze", files={"video": f})
        
        # Assertions
        assert response.status_code == 200
        data = response.json()
        assert "summary" in data
        assert "video_id" in data
        assert "frame_data" in data
        assert "squats" in data["summary"]
        assert "pushups" in data["summary"]
        
        print("API test passed successfully!")
        
    finally:
        # Clean up
        if os.path.exists(test_video_path):
            os.unlink(test_video_path)

def test_api_no_file():
    """Test API response when no file is provided"""
    response = requests.post("http://localhost:5000/analyze")
    assert response.status_code == 400
    assert "error" in response.json()

def test_api_invalid_file():
    """Test API response with invalid file type"""
    with tempfile.NamedTemporaryFile(suffix='.txt') as temp_file:
        temp_file.write(b"This is not a video file")
        temp_file.flush()
        
        with open(temp_file.name, "rb") as f:
            response = requests.post("http://localhost:5000/analyze", files={"video": f})
        
        assert response.status_code == 400
        assert "error" in response.json()

def test_health_endpoint():
    """Test the health check endpoint"""
    response = requests.get("http://localhost:5000/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"

if __name__ == "__main__":
    test_api_analyze()
    test_api_no_file()
    test_api_invalid_file()
    test_health_endpoint()
    print("All API tests passed!")
