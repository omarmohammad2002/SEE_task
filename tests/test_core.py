from pose.smoothing import EMASmoother
from pose.pose_estimator import PoseEstimator
from analysis.fsm import count_squats, count_pushups, calculate_angle
import numpy as np

def test_ema():
    """Test EMA smoother functionality"""
    smoother = EMASmoother(alpha=0.5)
    test_keypoints = [[1, 1]] * 33
    out = smoother.smooth(test_keypoints)
    assert len(out) == 33
    assert len(out[0]) == 2
    
    # Test smoothing effect
    out2 = smoother.smooth([[2, 2]] * 33)
    # Second output should be between original values due to smoothing
    assert 1 < out2[0][0] < 2
    print("EMA smoother test passed!")

def test_pose_estimator():
    """Test pose estimator functionality"""
    estimator = PoseEstimator()
    
    # Create a dummy frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    keypoints = estimator.get_pose_keypoints(frame)
    
    assert len(keypoints) == 33
    assert all(len(kp) == 2 for kp in keypoints)
    assert all(0 <= kp[0] <= 1 and 0 <= kp[1] <= 1 for kp in keypoints)
    print("Pose estimator test passed!")

def test_angle_calculation():
    """Test angle calculation function"""
    # Test 90 degree angle
    p1 = [0, 1]
    p2 = [0, 0]  # vertex
    p3 = [1, 0]
    angle = calculate_angle(p1, p2, p3)
    assert abs(angle - 90) < 1  # Allow small tolerance
    
    # Test 180 degree angle (straight line)
    p1 = [0, 0]
    p2 = [1, 0]
    p3 = [2, 0]
    angle = calculate_angle(p1, p2, p3)
    assert abs(angle - 180) < 1
    
    print("Angle calculation test passed!")

def test_exercise_counting():
    """Test exercise counting functions"""
    # Create dummy keypoint data simulating movement
    frames = []
    for i in range(100):
        # Create keypoints that simulate squat/pushup movement
        keypoints = [[0.5, 0.5]] * 33  # Initialize all keypoints
        
        # Simulate knee movement for squats (keypoints 25, 26 are knees)
        if len(keypoints) > 25:
            keypoints[25] = [0.4, 0.8 + 0.1 * np.sin(i * 0.3)]  # left knee
            keypoints[26] = [0.6, 0.8 + 0.1 * np.sin(i * 0.3)]  # right knee
        
        # Simulate hip movement (keypoints 23, 24 are hips)
        if len(keypoints) > 23:
            keypoints[23] = [0.4, 0.6 + 0.1 * np.sin(i * 0.3)]  # left hip
            keypoints[24] = [0.6, 0.6 + 0.1 * np.sin(i * 0.3)]  # right hip
            
        frames.append((i, keypoints))
    
    # Test squat counting
    squat_data, squat_summary = count_squats(frames)
    assert isinstance(squat_data, list)
    assert isinstance(squat_summary, dict)
    assert "total_reps" in squat_summary
    assert "good_form_reps" in squat_summary
    assert "common_issues" in squat_summary
    
    # Test pushup counting
    pushup_data, pushup_summary = count_pushups(frames)
    assert isinstance(pushup_data, list)
    assert isinstance(pushup_summary, dict)
    assert "total_reps" in pushup_summary
    assert "good_form_reps" in pushup_summary
    assert "common_issues" in pushup_summary
    
    print("Exercise counting test passed!")

if __name__ == "__main__":
    test_ema()
    test_pose_estimator()
    test_angle_calculation()
    test_exercise_counting()
    print("All core tests passed!")
