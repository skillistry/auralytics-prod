# import cv2
# from deepface import DeepFace
# import numpy as np

# class VideoAnalyzer:
#     # Define emotion weights for confidence analysis
#     EMOTION_WEIGHTS = {
#         "happy": 1.0,      # Highly confident
#         "neutral": 0.7,    # Moderately confident
#         "surprise": 0.4,   # Slightly confident
#         "angry": -0.3,     # Slightly unconfident
#         "disgust": -0.6,   # Unconfident
#         "fear": -0.9,      # Highly unconfident
#         "sad": -1.0        # Extremely unconfident
#     }
    
#     @classmethod
#     def analyze_emotions(cls, video_path):
#         """Analyze emotions from video frames"""
#         cap = cv2.VideoCapture(video_path)
        
#         if not cap.isOpened():
#             return {"error": "Unable to open video file."}

#         frame_count = 0
#         total_weighted_confidence = 0
#         valid_frames = 0
#         frame_details = []
#         emotion_totals = {emotion: 0 for emotion in cls.EMOTION_WEIGHTS.keys()}

#         while cap.isOpened():
#             ret, frame = cap.read()
#             if not ret:
#                 break  # End of video
            
#             # Only process every 5th frame to improve performance
#             frame_count += 1
#             if frame_count % 5 != 0:
#                 continue
                
#             try:
#                 # Analyze emotions using DeepFace
#                 analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

#                 if analysis and isinstance(analysis, list):
#                     first_face = analysis[0]
#                     emotions = first_face['emotion']  # Dictionary of emotions with confidence values
                    
#                     total_emotion_confidence = sum(emotions.values())  # Sum of all emotion scores

#                     if total_emotion_confidence > 0:
#                         weighted_score = 0
#                         frame_emotions = {}

#                         for emotion, confidence in emotions.items():
#                             normalized_confidence = confidence / total_emotion_confidence  # Normalize
#                             frame_emotions[emotion] = confidence  # Store raw confidence values
#                             if emotion in cls.EMOTION_WEIGHTS:
#                                 weighted_score += normalized_confidence * cls.EMOTION_WEIGHTS[emotion]
#                                 emotion_totals[emotion] += normalized_confidence

#                         # Determine dominant emotion
#                         dominant_emotion = max(emotions, key=emotions.get)

#                         # Store frame-wise details
#                         frame_details.append({
#                             "Frame": frame_count,
#                             "Dominant_Emotion": dominant_emotion,
#                             "Weighted_Score": weighted_score
#                         })
                        
#                         total_weighted_confidence += weighted_score
#                         valid_frames += 1

#             except Exception as e:
#                 print(f"Frame {frame_count}: Error processing frame - {e}")
        
#         cap.release()

#         if valid_frames == 0:
#             return {"error": "No faces detected in the video."}

#         # Compute final confidence score (scale to 0-100)
#         confidence_score_raw = total_weighted_confidence / valid_frames
#         # Convert from range [-1, 1] to [0, 100]
#         confidence_score = ((confidence_score_raw + 1) / 2) * 100
        
#         # Calculate emotion percentages
#         emotion_percentages = {}
#         for emotion in emotion_totals:
#             if valid_frames > 0:
#                 emotion_percentages[emotion] = (emotion_totals[emotion] / valid_frames) * 100
#             else:
#                 emotion_percentages[emotion] = 0

#         result = {
#             "confidence_score": round(confidence_score, 2),
#             "frames_analyzed": valid_frames,
#             "total_frames": frame_count,
#             "emotion_percentages": {k: round(v, 2) for k, v in emotion_percentages.items()},
#             "frame_details": frame_details[:10]  # Only send first 10 frames for brevity
#         }
        
#         return result


import cv2
from deepface import DeepFace
import numpy as np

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
    
    @classmethod
    def analyze_emotions(cls, video_path):
        """Analyze emotions from video frames"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return {"error": "Unable to open video file."}

        frame_count = 0
        total_weighted_confidence = 0
        valid_frames = 0
        frame_details = []
        emotion_totals = {emotion: 0 for emotion in cls.EMOTION_WEIGHTS.keys()}

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break  # End of video
            
            # Only process every 5th frame to improve performance
            frame_count += 1
            if frame_count % 5 != 0:
                continue
                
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

                        # Store frame-wise details
                        frame_details.append({
                            "Frame": int(frame_count),  # Convert to standard int
                            "Dominant_Emotion": dominant_emotion,
                            "Weighted_Score": float(weighted_score)  # Convert to standard float
                        })
                        
                        total_weighted_confidence += weighted_score
                        valid_frames += 1

            except Exception as e:
                print(f"Frame {frame_count}: Error processing frame - {e}")
        
        cap.release()

        if valid_frames == 0:
            return {"error": "No faces detected in the video."}

        # Compute final confidence score (scale to 0-100)
        confidence_score_raw = total_weighted_confidence / valid_frames
        # Convert from range [-1, 1] to [0, 100]
        confidence_score = ((confidence_score_raw + 1) / 2) * 100
        
        # Calculate emotion percentages
        emotion_percentages = {}
        for emotion in emotion_totals:
            if valid_frames > 0:
                emotion_percentages[emotion] = (emotion_totals[emotion] / valid_frames) * 100
            else:
                emotion_percentages[emotion] = 0

        # Ensure all values are JSON serializable
        result = {
            "confidence_score": float(round(confidence_score, 2)),
            "frames_analyzed": int(valid_frames),
            "total_frames": int(frame_count),
            "emotion_percentages": {k: float(round(v, 2)) for k, v in emotion_percentages.items()},
            "frame_details": frame_details[:10]  # Only send first 10 frames for brevity
        }
        
        return result