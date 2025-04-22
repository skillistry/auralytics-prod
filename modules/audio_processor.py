import os
import speech_recognition as sr
import moviepy as mp
import subprocess

class AudioProcessor:
    @staticmethod
    def extract_audio(video_path):
        """Extract audio from video file"""
        audio_path = f"{os.path.splitext(video_path)[0]}.wav"
        try:
            video = mp.VideoFileClip(video_path)
            if video.audio is None:
                print(f"No audio stream found in the video file: {video_path}")
                return None
            
            # Explicitly set output parameters for the audio extraction
            video.audio.write_audiofile(
                audio_path,
                codec='pcm_s16le',  # Use standard wav codec
                ffmpeg_params=["-ac", "1"]  # Convert to mono for better speech recognition
            )
            video.close()
            return audio_path
        except Exception as e:
            print(f"Error extracting audio: {e}")
            # Try a fallback approach with direct ffmpeg command
            try:
                cmd = ["ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "1", audio_path]
                subprocess.run(cmd, check=True, capture_output=True)
                return audio_path
            except Exception as fallback_error:
                print(f"Fallback extraction also failed: {fallback_error}")
                return None

    @staticmethod
    def transcribe_audio(audio_path):
        """Convert audio to text using speech recognition"""
        recognizer = sr.Recognizer()
        try:
            with sr.AudioFile(audio_path) as source:
                audio_data = recognizer.record(source)
                text = recognizer.recognize_google(audio_data)
                return text
        except Exception as e:
            print(f"Error transcribing audio: {e}")
            return "Could not transcribe audio"

