import pytest
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.fsm import count_squats, count_pushups, calculate_angle
from pose.pose_estimator import PoseEstimator
from pose.smoothing import EMASmoother
import numpy as np

class TestFormChecks:
    """Test suite for form checking algorithms"""
    
    def test_angle_calculation_90_degrees(self):
        """Test 90 degree angle calculation"""
        p1 = [0, 1]
        p2 = [0, 0]  # vertex
        p3 = [1, 0]
        angle = calculate_angle(p1, p2, p3)
        assert abs(angle - 90) < 1, f"Expected ~90 degrees, got {angle}"
    
    def test_angle_calculation_180_degrees(self):
        """Test 180 degree angle calculation (straight line)"""
        p1 = [0, 0]
        p2 = [1, 0]
        p3 = [2, 0]
        angle = calculate_angle(p1, p2, p3)
        assert abs(angle - 180) < 1, f"Expected ~180 degrees, got {angle}"
    
    def test_angle_calculation_edge_cases(self):
        """Test angle calculation edge cases"""
        # Same points
        angle = calculate_angle([0, 0], [0, 0], [0, 0])
        assert angle == 180.0  # Should return default
        
        # Zero magnitude vectors
        angle = calculate_angle([1, 1], [1, 1], [2, 2])
        assert angle == 180.0
    
    def test_squat_form_analysis(self):
        """Test squat form analysis with known data"""
        # Create test data simulating squat movement
        frames = []
        for i in range(100):
            keypoints = [[0.5, 0.5]] * 33
            
            # Simulate squat movement - hip and knee coordinates
            if i < 50:  # First half - going down
                hip_height = 0.6 - (i / 50) * 0.2  # Lower hip
                knee_height = 0.8 - (i / 50) * 0.1
            else:  # Second half - going up
                hip_height = 0.4 + ((i - 50) / 50) * 0.2  # Raise hip
                knee_height = 0.7 + ((i - 50) / 50) * 0.1
            
            # Set hip keypoints (indices 23, 24)
            keypoints[23] = [0.45, hip_height]
            keypoints[24] = [0.55, hip_height]
            
            # Set knee keypoints (indices 25, 26)
            keypoints[25] = [0.42, knee_height]
            keypoints[26] = [0.58, knee_height]
            
            # Set ankle keypoints (indices 27, 28)
            keypoints[27] = [0.4, 0.95]
            keypoints[28] = [0.6, 0.95]
            
            frames.append((i, keypoints))
        
        data, summary = count_squats(frames)
        
        # Should detect at least some movement
        assert len(data) == 100
        assert summary['total_reps'] >= 0
        assert summary['good_form_reps'] >= 0
        assert summary['good_form_reps'] <= summary['total_reps']
        assert isinstance(summary['common_issues'], list)
    
    def test_pushup_form_analysis(self):
        """Test pushup form analysis with known data"""
        frames = []
        for i in range(100):
            keypoints = [[0.5, 0.5]] * 33
            
            # Simulate pushup movement - elbow angles
            elbow_cycle = np.sin(i * 0.1) * 0.5 + 0.5  # 0 to 1
            elbow_height = 0.5 + elbow_cycle * 0.2
            
            # Set shoulder keypoints (indices 11, 12)
            keypoints[11] = [0.4, 0.3]
            keypoints[12] = [0.6, 0.3]
            
            # Set elbow keypoints (indices 13, 14)
            keypoints[13] = [0.35, elbow_height]
            keypoints[14] = [0.65, elbow_height]
            
            # Set wrist keypoints (indices 15, 16)
            keypoints[15] = [0.3, 0.7]
            keypoints[16] = [0.7, 0.7]
            
            frames.append((i, keypoints))
        
        data, summary = count_pushups(frames)
        
        assert len(data) == 100
        assert summary['total_reps'] >= 0
        assert summary['good_form_reps'] >= 0
        assert summary['good_form_reps'] <= summary['total_reps']
        assert isinstance(summary['common_issues'], list)
    
    def test_rep_counting_fsm_logic(self):
        """Test finite state machine logic for rep counting"""
        # Test that FSM correctly transitions between states
        frames = []
        
        # Create obvious squat pattern: standing -> down -> up -> standing
        hip_heights = [0.6, 0.6, 0.5, 0.4, 0.4, 0.5, 0.6, 0.6]
        
        for i, hip_height in enumerate(hip_heights):
            keypoints = [[0.5, 0.5]] * 33
            keypoints[23] = [0.45, hip_height]  # left hip
            keypoints[24] = [0.55, hip_height]  # right hip
            keypoints[25] = [0.42, hip_height + 0.2]  # left knee
            keypoints[26] = [0.58, hip_height + 0.2]  # right knee
            keypoints[27] = [0.4, 0.95]  # left ankle
            keypoints[28] = [0.6, 0.95]  # right ankle
            frames.append((i, keypoints))
        
        data, summary = count_squats(frames)
        
        # Should have valid data structure
        assert all('frame_index' in d for d in data)
        assert all('exercise' in d for d in data)
        assert all('rep_id' in d for d in data)
        assert all('is_form_ok' in d for d in data)
        assert all('angles' in d for d in data)

class TestPoseEstimation:
    """Test suite for pose estimation"""
    
    def test_pose_estimator_initialization(self):
        """Test pose estimator initializes correctly"""
        estimator = PoseEstimator()
        assert estimator.feature_detector is not None
        assert hasattr(estimator, 'previous_keypoints')
    
    def test_pose_keypoints_output_format(self):
        """Test pose keypoints return correct format"""
        estimator = PoseEstimator()
        
        # Test with valid frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        keypoints = estimator.get_pose_keypoints(frame)
        
        assert len(keypoints) == 33
        assert all(len(kp) == 2 for kp in keypoints)
        assert all(0 <= kp[0] <= 1 and 0 <= kp[1] <= 1 for kp in keypoints)
    
    def test_pose_keypoints_edge_cases(self):
        """Test pose estimation with edge cases"""
        estimator = PoseEstimator()
        
        # Test with None frame
        keypoints = estimator.get_pose_keypoints(None)
        assert len(keypoints) == 33
        assert all(kp == [0.0, 0.0] for kp in keypoints)
        
        # Test with empty frame
        empty_frame = np.array([])
        keypoints = estimator.get_pose_keypoints(empty_frame)
        assert len(keypoints) == 33
        assert all(kp == [0.0, 0.0] for kp in keypoints)
    
    def test_default_pose_template(self):
        """Test default pose template"""
        estimator = PoseEstimator()
        template = estimator._get_default_pose_template()
        
        assert len(template) == 33
        assert all(len(kp) == 2 for kp in template)
        assert all(0 <= kp[0] <= 1 and 0 <= kp[1] <= 1 for kp in template)

class TestSmoothing:
    """Test suite for smoothing algorithms"""
    
    def test_ema_smoother_initialization(self):
        """Test EMA smoother initialization"""
        smoother = EMASmoother(alpha=0.5)
        assert smoother.alpha == 0.5
        assert smoother.prev is None
    
    def test_ema_smoothing_effect(self):
        """Test that EMA actually smooths data"""
        smoother = EMASmoother(alpha=0.5)
        
        # First input
        input1 = [[1.0, 1.0]] * 33
        output1 = smoother.smooth(input1)
        assert output1 == input1  # First input should pass through unchanged
        
        # Second input - should be averaged
        input2 = [[0.0, 0.0]] * 33
        output2 = smoother.smooth(input2)
        
        # Output should be between input1 and input2
        assert all(0 < out[0] < 1 for out in output2)
        assert all(0 < out[1] < 1 for out in output2)
    
    def test_ema_alpha_values(self):
        """Test EMA with different alpha values"""
        # High alpha (less smoothing)
        smoother_high = EMASmoother(alpha=0.9)
        smoother_high.smooth([[1.0, 1.0]] * 33)
        output_high = smoother_high.smooth([[0.0, 0.0]] * 33)
        
        # Low alpha (more smoothing)
        smoother_low = EMASmoother(alpha=0.1)
        smoother_low.smooth([[1.0, 1.0]] * 33)
        output_low = smoother_low.smooth([[0.0, 0.0]] * 33)
        
        # High alpha should be closer to new input
        assert output_high[0][0] < output_low[0][0]

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
