import os
import json
from dotenv import load_dotenv
import google.generativeai as genai
from pydantic import BaseModel
from typing import List, Dict, Optional

class Analysis(BaseModel):
    pronunciation_issues: List[Dict[str, str]]
    formatted_text: str

class SpeechAnalyzer:
    def __init__(self, api_key=None):

        if api_key is None:
            load_dotenv()
            api_key = os.getenv("GEMINI_API_KEY")
            
        if not api_key:
            raise ValueError("Gemini API key is required")
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(
            model_name="models/gemini-1.5-pro",
            generation_config={
                "temperature": 0.6,
                "top_p": 0.9,
                "top_k": 40,
                "max_output_tokens": 1000,
                "response_mime_type": "application/json",
            },
        )

    def analyze_audio(self, audio_path) -> Optional[Analysis]:
        """
        Analyze an audio file for pronunciation issues using Gemini's multimodal capabilities.
        
        Args:
            audio_path: Path to the audio file to analyze
            
        Returns:
            Analysis object or None if there was an error
        """
        try:
            with open(audio_path, "rb") as audio_file:
                # Prompt with explicit JSON structure and examples
                prompt = """
                Analyze the spoken content in this audio file. Transcribe the audio and identify pronunciation issues.
                
                Your response must be a valid JSON object with EXACTLY these two keys:
                1. "pronunciation_issues": An array of objects where each object contains "word", "correction", and "phonetic" as direct keys
                2. "formatted_text": A string containing the transcribed and corrected text
                
                Example of the expected JSON structure:
                {
                  "pronunciation_issues": [
                    {
                      "word": "example",
                      "correction": "eg-ZAM-pel",
                      "phonetic": "ɪɡˈzæmpəl"
                    }
                  ],
                  "formatted_text": "This is the transcribed text."
                }
                
                NOTE:
                1. Only return valid JSON without any additional text, explanations, or markdown formatting.
                2. If audio doesn't contain any transcription or pronunciation issues, return an empty array for "pronunciation_issues" and an empty string for "formatted_text".
                """
                
                audio_data = audio_file.read()
                response = self.model.generate_content(
                    [prompt, {"mime_type": "audio/wav", "data": audio_data}]
                )
                
                # Parse the JSON response
                try:
                    analysis_data = json.loads(response.text)
                    return Analysis(**analysis_data)
                    
                except json.JSONDecodeError:
                    print(f"Failed to parse JSON response: {response.text}")
                    return None
                    
        except FileNotFoundError:
            print(f"Audio file not found: {audio_path}")
            return None
        except Exception as e:
            print(f"Unexpected error: {e}")
            return None
