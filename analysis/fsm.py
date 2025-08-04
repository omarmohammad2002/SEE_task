import math

def calculate_angle(p1, p2, p3):
    """Calculate angle between three points (p2 is the vertex)"""
    try:
        # Vector from p2 to p1
        v1 = [p1[0] - p2[0], p1[1] - p2[1]]
        # Vector from p2 to p3
        v2 = [p3[0] - p2[0], p3[1] - p2[1]]
        
        # Calculate dot product and magnitudes
        dot_product = v1[0] * v2[0] + v1[1] * v2[1]
        mag1 = math.sqrt(v1[0]**2 + v1[1]**2)
        mag2 = math.sqrt(v2[0]**2 + v2[1]**2)
        
        if mag1 == 0 or mag2 == 0:
            return 180.0
            
        # Calculate angle in degrees
        cos_angle = dot_product / (mag1 * mag2)
        cos_angle = max(-1, min(1, cos_angle))  # Clamp to [-1, 1]
        angle = math.degrees(math.acos(cos_angle))
        return angle
    except:
        return 180.0

def count_squats(frames):
    """
    Analyze squat movements using hip and knee angles.
    Squat detection based on hip height and knee angle changes.
    """
    data = []
    count = 0
    good = 0
    prev_hip_height = None
    in_squat = False
    min_knee_angle = 180
    rep_start_frame = 0
    
    for frame_index, keypoints in frames:
        # Key landmarks for squat analysis
        # Using MediaPose-style indices: hip=23/24, knee=25/26, ankle=27/28
        left_hip = keypoints[23] if len(keypoints) > 23 else [0.5, 0.6]
        right_hip = keypoints[24] if len(keypoints) > 24 else [0.5, 0.6]
        left_knee = keypoints[25] if len(keypoints) > 25 else [0.5, 0.8]
        right_knee = keypoints[26] if len(keypoints) > 26 else [0.5, 0.8]
        left_ankle = keypoints[27] if len(keypoints) > 27 else [0.5, 0.95]
        right_ankle = keypoints[28] if len(keypoints) > 28 else [0.5, 0.95]
        
        # Calculate average hip height and knee angles
        hip_height = (left_hip[1] + right_hip[1]) / 2
        left_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
        right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)
        avg_knee_angle = (left_knee_angle + right_knee_angle) / 2
        
        # Squat detection logic
        is_form_ok = True
        issues = []
        
        if prev_hip_height is not None:
            hip_change = hip_height - prev_hip_height
            
            # Detect squat down phase (hip lowering, knee angle decreasing)
            if not in_squat and hip_change > 0.02 and avg_knee_angle < 150:
                in_squat = True
                rep_start_frame = frame_index
                min_knee_angle = avg_knee_angle
                
            # Track minimum knee angle during squat
            if in_squat:
                min_knee_angle = min(min_knee_angle, avg_knee_angle)
                
            # Detect squat up phase (hip rising, completing the rep)
            if in_squat and hip_change < -0.01 and avg_knee_angle > min_knee_angle + 20:
                count += 1
                in_squat = False
                
                # Form Assessment: Check for proper depth
                if min_knee_angle > 110:  # Insufficient depth
                    issues.append("INSUFFICIENT_DEPTH")
                    is_form_ok = False
                    
                # Form Assessment: Check knee tracking (knee should not go too far over toe)
                knee_ankle_offset_left = abs(left_knee[0] - left_ankle[0])
                knee_ankle_offset_right = abs(right_knee[0] - right_ankle[0])
                avg_knee_offset = (knee_ankle_offset_left + knee_ankle_offset_right) / 2
                
                if avg_knee_offset > 0.15:  # Excessive knee tracking
                    issues.append("KNEE_VALGUS")
                    is_form_ok = False
                    
                if min_knee_angle < 70:   # Too deep, potential form issue
                    issues.append("EXCESSIVE_DEPTH")
                    is_form_ok = False
                    
                if is_form_ok:
                    good += 1
        
        # Record frame data with exact structure as required
        data.append({
            "frame_index": frame_index,
            "exercise": "squat",
            "rep_id": count,
            "is_form_ok": is_form_ok,
            "angles": {
                "knee": avg_knee_angle,
                "left_knee": left_knee_angle,
                "right_knee": right_knee_angle
            }
        })
        
        prev_hip_height = hip_height
    
    # Determine common issues
    common_issues = []
    if count > 0:
        insufficient_depth_count = sum(1 for d in data if "INSUFFICIENT_DEPTH" in str(d.get("angles", {})))
        if insufficient_depth_count > count * 0.5:
            common_issues.append("INSUFFICIENT_DEPTH")
    
    return data, {
        "total_reps": count,
        "good_form_reps": good,
        "common_issues": common_issues
    }

def count_pushups(frames):
    """
    Analyze pushup movements using elbow angles and body alignment.
    """
    data = []
    count = 0
    good = 0
    prev_elbow_angle = None
    in_pushup = False
    min_elbow_angle = 180
    
    for frame_index, keypoints in frames:
        # Key landmarks for pushup analysis
        # shoulder=11/12, elbow=13/14, wrist=15/16
        left_shoulder = keypoints[11] if len(keypoints) > 11 else [0.4, 0.3]
        right_shoulder = keypoints[12] if len(keypoints) > 12 else [0.6, 0.3]
        left_elbow = keypoints[13] if len(keypoints) > 13 else [0.35, 0.5]
        right_elbow = keypoints[14] if len(keypoints) > 14 else [0.65, 0.5]
        left_wrist = keypoints[15] if len(keypoints) > 15 else [0.3, 0.7]
        right_wrist = keypoints[16] if len(keypoints) > 16 else [0.7, 0.7]
        
        # Calculate elbow angles
        left_elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
        right_elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
        avg_elbow_angle = (left_elbow_angle + right_elbow_angle) / 2
        
        is_form_ok = True
        
        if prev_elbow_angle is not None:
            angle_change = avg_elbow_angle - prev_elbow_angle
            
            # Detect pushup down phase (elbow angle decreasing)
            if not in_pushup and angle_change < -5 and avg_elbow_angle < 120:
                in_pushup = True
                min_elbow_angle = avg_elbow_angle
                
            # Track minimum elbow angle
            if in_pushup:
                min_elbow_angle = min(min_elbow_angle, avg_elbow_angle)
                
            # Detect pushup up phase (elbow angle increasing, completing rep)
            if in_pushup and angle_change > 5 and avg_elbow_angle > min_elbow_angle + 30:
                count += 1
                in_pushup = False
                
                # Form Assessment: Check body line integrity (hip, shoulder, ankle alignment)
                left_hip = keypoints[23] if len(keypoints) > 23 else [0.45, 0.6]
                left_ankle = keypoints[27] if len(keypoints) > 27 else [0.4, 0.95]
                
                # Calculate body line deviation
                shoulder_hip_slope = (left_shoulder[1] - left_hip[1]) / max(abs(left_shoulder[0] - left_hip[0]), 0.001)
                hip_ankle_slope = (left_hip[1] - left_ankle[1]) / max(abs(left_hip[0] - left_ankle[0]), 0.001)
                body_line_deviation = abs(shoulder_hip_slope - hip_ankle_slope)
                
                if body_line_deviation > 0.5:  # Body line break
                    is_form_ok = False
                
                # Form Assessment: Check elbow flare
                elbow_shoulder_distance_left = abs(left_elbow[0] - left_shoulder[0])
                elbow_shoulder_distance_right = abs(right_elbow[0] - right_shoulder[0])
                avg_elbow_flare = (elbow_shoulder_distance_left + elbow_shoulder_distance_right) / 2
                
                if avg_elbow_flare > 0.25:  # Excessive elbow flare
                    is_form_ok = False
                
                # Check range of motion
                if min_elbow_angle > 110:  # Insufficient depth
                    is_form_ok = False
                elif min_elbow_angle < 60:   # Too deep
                    is_form_ok = False
                    
                if is_form_ok:
                    good += 1
        
        data.append({
            "frame_index": frame_index,
            "exercise": "pushup",
            "rep_id": count,
            "is_form_ok": is_form_ok,
            "angles": {
                "elbow": avg_elbow_angle,
                "left_elbow": left_elbow_angle,
                "right_elbow": right_elbow_angle
            }
        })
        
        prev_elbow_angle = avg_elbow_angle
    
    common_issues = []
    if good < count * 0.7:  # If more than 30% have form issues
        common_issues.append("BODY_LINE_BREAK")
    
    return data, {
        "total_reps": count,
        "good_form_reps": good,
        "common_issues": common_issues
    }
