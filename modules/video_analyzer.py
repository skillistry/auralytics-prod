import cv2
from deepface import DeepFace
import numpy as np
import time

class VideoAnalyzer:
    # Define emotion weights for confidence analysis
    EMOTION_WEIGHTS = {
        "happy": 1.0,      # Highly confident
        "neutral": 0.7,    # Moderately confident
        "surprise": 0.4,   # Slightly confident
        "angry": -0.3,     # Slightly unconfident
        "disgust": -0.6,   # Unconfident
        "fear": -0.9,      # Highly unconfident
        "sad": -1.0        # Extremely unconfident
    }
    
    # Define eye blink rate weights for confidence analysis
    # Research suggests average blink rate is 15-20 blinks per minute
    # Lower than normal blink rate can indicate high focus/concentration
    # Higher than normal can indicate nervousness or discomfort
    BLINK_RATE_CONFIDENCE = {
        "very_low": 0.7,    # 0-5 blinks per minute - high focus/concentration
        "low": 0.9,         # 6-10 blinks per minute - focused
        "normal": 0.6,      # 11-20 blinks per minute - normal
        "high": -0.3,       # 21-30 blinks per minute - slight nervousness
        "very_high": -0.8   # 30+ blinks per minute - anxiety/discomfort
    }
    
    def __init__(self):
        # Load pre-trained classifiers for eye detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        
        # Variables for blink detection
        self.blink_threshold = 0.15  # Minimum time between blinks to avoid false counts
        self.history_length = 3  # Number of frames to consider for state changes
    
    def _categorize_blink_rate(self, blinks_per_minute):
        """Categorize blink rate into confidence-related categories"""
        if blinks_per_minute <= 5:
            return "very_low"
        elif blinks_per_minute <= 10:
            return "low"
        elif blinks_per_minute <= 20:
            return "normal"
        elif blinks_per_minute <= 30:
            return "high"
        else:
            return "very_high"
    
    def detect_blinks(self, frame, eye_status_history):
        """Detect eye blinks in a single frame"""
        
        # Convert to grayscale for better detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Improve contrast using histogram equalization
        gray = cv2.equalizeHist(gray)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        
        # Variable to track if eyes are detected in current frame
        current_eyes_detected = False
        
        for (x, y, w, h) in faces:
            # Region of interest for eyes
            roi_gray = gray[y:int(y+h*0.6), x:x+w]  # Focus on upper half of face for better eye detection
            
            # Detect eyes
            eyes = self.eye_cascade.detectMultiScale(roi_gray, 1.1, 4, minSize=(25, 25))
            
            # Check if eyes are detected
            if len(eyes) >= 1:
                current_eyes_detected = True
        
        # Update eye status history
        eye_status_history.append(current_eyes_detected)
        if len(eye_status_history) > self.history_length:
            eye_status_history.pop(0)
        
        # Check for blink pattern: open -> closed -> open
        blink_detected = False
        if (len(eye_status_history) >= 3 and 
            eye_status_history[-3] and  # Eyes were open
            not eye_status_history[-2] and  # Eyes were closed
            eye_status_history[-1]):  # Eyes are open again
            
            blink_detected = True
        
        return blink_detected, current_eyes_detected, eye_status_history
    
    @classmethod
    def analyze_emotions(cls, video_path):
        """Analyze emotions and eye blinks from video frames"""
        analyzer = cls()
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return {"error": "Unable to open video file."}

        # Variables for tracking
        frame_count = 0
        total_weighted_confidence = 0
        valid_frames = 0
        frame_details = []
        emotion_totals = {emotion: 0 for emotion in cls.EMOTION_WEIGHTS.keys()}
        
        # Variables for blink detection
        blink_counter = 0
        last_blink_time = time.time()
        eye_status_history = []
        start_time = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break  # End of video
            
            frame_count += 1
            
            # Process frame for emotion analysis
            emotion_data = None
            dominant_emotion = None
            weighted_emotion_score = 0

            try:
                # Analyze emotions using DeepFace
                analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

                if analysis and isinstance(analysis, list):
                    first_face = analysis[0]
                    emotions = first_face['emotion']  # Dictionary of emotions with confidence values
                    
                    # Convert NumPy values to Python native types
                    emotions = {k: float(v) if hasattr(v, 'item') else v for k, v in emotions.items()}
                    
                    total_emotion_confidence = sum(emotions.values())  # Sum of all emotion scores

                    if total_emotion_confidence > 0:
                        weighted_score = 0
                        frame_emotions = {}

                        for emotion, confidence in emotions.items():
                            normalized_confidence = confidence / total_emotion_confidence  # Normalize
                            frame_emotions[emotion] = confidence  # Store raw confidence values
                            if emotion in cls.EMOTION_WEIGHTS:
                                weighted_score += normalized_confidence * cls.EMOTION_WEIGHTS[emotion]
                                emotion_totals[emotion] += normalized_confidence

                        # Determine dominant emotion
                        dominant_emotion = max(emotions, key=emotions.get)
                        weighted_emotion_score = weighted_score
                        emotion_data = emotions

                        total_weighted_confidence += weighted_score
                        valid_frames += 1

            except Exception as e:
                print(f"Frame {frame_count}: Error processing frame for emotions - {e}")
            
            # Process frame for eye blink detection (every frame)
            try:
                blink_detected, eyes_open, eye_status_history = analyzer.detect_blinks(frame, eye_status_history)
                
                if blink_detected and time.time() - last_blink_time > analyzer.blink_threshold:
                    blink_counter += 1
                    last_blink_time = time.time()
            except Exception as e:
                print(f"Frame {frame_count}: Error processing frame for blinks - {e}")
            
            # Store frame details if emotion was analyzed
            if emotion_data and frame_count % 5 == 0:
                # Calculate elapsed time in minutes
                elapsed_time = (time.time() - start_time) / 60
                blinks_per_minute = blink_counter / elapsed_time if elapsed_time > 0 else 0
                
                blink_rate_category = analyzer._categorize_blink_rate(blinks_per_minute)
                blink_confidence_score = cls.BLINK_RATE_CONFIDENCE[blink_rate_category]
                
                # Combine emotion and blink analysis
                combined_score = weighted_emotion_score  # Will be updated later with blink data
                
                frame_details.append({
                    "Frame": int(frame_count),
                    "Dominant_Emotion": dominant_emotion,
                    "Weighted_Score": float(weighted_emotion_score)  # Keep existing format
                })
        
        cap.release()

        if valid_frames == 0:
            return {"error": "No faces detected in the video."}

        # Calculate elapsed time in minutes
        total_time = (time.time() - start_time) / 60
        blinks_per_minute = blink_counter / total_time if total_time > 0 else 0
        
        # Get blink rate confidence score
        blink_rate_category = analyzer._categorize_blink_rate(blinks_per_minute)
        blink_confidence_score = cls.BLINK_RATE_CONFIDENCE[blink_rate_category]
        
        # Compute final emotional confidence score (scale to 0-100)
        emotion_confidence_raw = total_weighted_confidence / valid_frames if valid_frames > 0 else 0
        # Convert from range [-1, 1] to [0, 100]
        emotion_confidence_score = ((emotion_confidence_raw + 1) / 2) * 100
        
        # Calculate blink confidence score (scale to 0-100)
        blink_confidence_scaled = ((blink_confidence_score + 1) / 2) * 100
        
        # Combined confidence score (equal weighting)
        combined_confidence = (emotion_confidence_score + blink_confidence_scaled) / 2
        
        # Calculate emotion percentages
        emotion_percentages = {}
        for emotion in emotion_totals:
            if valid_frames > 0:
                emotion_percentages[emotion] = (emotion_totals[emotion] / valid_frames) * 100
            else:
                emotion_percentages[emotion] = 0

        # Ensure all values are JSON serializable
        result = {
            "confidence_score": float(round(combined_confidence, 2)),
            "frames_analyzed": int(valid_frames),
            "total_frames": int(frame_count),
            "emotion_percentages": {k: float(round(v, 2)) for k, v in emotion_percentages.items()},
            "frame_details": frame_details[:10]  # Only send first 10 frames for brevity
        }
        
        return result