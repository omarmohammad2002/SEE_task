from pose.pose_estimator import PoseEstimator
from pose.smoothing import EMASmoother
from analysis.fsm import count_squats, count_pushups
import cv2
import os

def analyze_video(video_path, video_id):
    """
    Analyze video for exercise detection and form evaluation.
    Returns analysis results with error handling.
    """
    try:
        # Validate input
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        # Initialize components
        pose_model = PoseEstimator()
        smoother = EMASmoother(alpha=0.3)  # Reduced alpha for more smoothing

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        frame_index = 0
        keypoints_history = []
        failed_frames = 0

        print(f"Processing video: {total_frames} frames at {fps} FPS")

        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            try:
                # Get pose keypoints
                keypoints = pose_model.get_pose_keypoints(frame)
                if keypoints:
                    # Apply smoothing
                    keypoints = smoother.smooth(keypoints)
                    keypoints_history.append((frame_index, keypoints))
                else:
                    failed_frames += 1
                    
            except Exception as e:
                print(f"Error processing frame {frame_index}: {str(e)}")
                failed_frames += 1
                
            frame_index += 1
            
            # Progress indication for long videos
            if frame_index % 100 == 0:
                print(f"Processed {frame_index}/{total_frames} frames")
                
        cap.release()

        # Check if we have enough data for analysis
        if len(keypoints_history) < 10:
            raise ValueError("Insufficient pose data detected. Video may be too short or pose detection failed.")
        
        print(f"Pose detection completed. {len(keypoints_history)} frames processed, {failed_frames} frames failed")

        # Perform exercise analysis
        squat_data, squat_summary = count_squats(keypoints_history)
        pushup_data, pushup_summary = count_pushups(keypoints_history)

        # Combine frame data
        frame_data = squat_data + pushup_data
        
        # Sort by frame index
        frame_data.sort(key=lambda x: x['frame_index'])

        result = {
            "video_id": video_id,
            "video_info": {
                "total_frames": total_frames,
                "fps": fps,
                "duration_seconds": total_frames / fps if fps > 0 else 0,
                "frames_analyzed": len(keypoints_history),
                "frames_failed": failed_frames
            },
            "summary": {
                "squats": squat_summary,
                "pushups": pushup_summary
            },
            "frame_data": frame_data
        }
        
        print("Analysis completed successfully")
        return result
        
    except Exception as e:
        print(f"Error during video analysis: {str(e)}")
        # Return error result instead of crashing
        return {
            "video_id": video_id,
            "error": str(e),
            "video_info": {
                "total_frames": 0,
                "fps": 0,
                "duration_seconds": 0,
                "frames_analyzed": 0,
                "frames_failed": 0
            },
            "summary": {
                "squats": {"total_reps": 0, "good_form_reps": 0, "common_issues": ["ANALYSIS_FAILED"]},
                "pushups": {"total_reps": 0, "good_form_reps": 0, "common_issues": ["ANALYSIS_FAILED"]}
            },
            "frame_data": []
        }
