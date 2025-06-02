import os
import json
import google.generativeai as genai
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class SkillsMatch(BaseModel):
    matched: List[str]
    missing: List[str]

class ResumeAnalysis(BaseModel):
    match_summary: str
    skills_match: SkillsMatch
    role_relevance: str
    recommendations: List[str]
    
class ResumeAnalyzer:
    def __init__(self, api_key=None):
        # Use provided API key or load from environment
        if api_key is None:
            load_dotenv()
            api_key = os.getenv("GEMINI_API_KEY")
            
        if not api_key:
            raise ValueError("Gemini API key is required")
            
        # Configure the generation settings
        self.generation_config = {
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 64,
            "max_output_tokens": 65536,
            "response_mime_type": "application/json",
        }

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(
            model_name="gemini-2.5-flash-preview-04-17",
            generation_config=self.generation_config,
            system_instruction="""
                You are an expert HR assistant analyzing resumes against job descriptions. 
                Provide detailed analysis on how well candidates match the job requirements.
                Focus on skills alignment, experience relevance, and provide actionable recommendations.
                Always return valid JSON with the exact structure provided in the prompt.
            """
        )
    
    def upload_files(self, file_paths: List[str]) -> List[Any]:
        """Upload files to Gemini for analysis"""
        uploaded_files = []
        for file_path in file_paths:
            try:
                uploaded_file = genai.upload_file(file_path, mime_type="application/pdf")
                uploaded_files.append(uploaded_file)
            except Exception as e:
                print(f"Error uploading {file_path}: {e}")
        return uploaded_files
    
    def analyze_resumes(self, resume_paths: List[str], job_description: str) -> List[Optional[ResumeAnalysis]]:
        """
        Analyze multiple resumes against a job description
        
        Args:
            resume_paths: List of paths to resume PDF files
            job_description: The job description text
            
        Returns:
            List of ResumeAnalysis objects for each resume
        """
        results = []
        
        try:
            # Upload all resumes to Gemini
            uploaded_files = self.upload_files(resume_paths)
            
            if not uploaded_files:
                print("Failed to upload any resumes")
                return []
            
            # Process each resume individually for better results
            for i, uploaded_file in enumerate(uploaded_files):
                filename = os.path.basename(resume_paths[i])
                
                prompt = f"""
                    Analyze this resume against the following job description. 
                    
                    JOB DESCRIPTION:
                    {job_description}
                    
                    RESUME FILENAME: {filename}
                    
                    Review the resume carefully and provide a detailed analysis in the following JSON format:
                    
                    {{
                        "match_summary": "A thorough summary of how well the resume aligns with the job description.",
                        "resume_score": 85,  # Example score, adjust based on your scoring logic from 0 to 100
                        "skills_match": {{
                            "matched": ["skill1", "skill2", "..."],
                            "missing": ["expected_skill1", "expected_skill2", "..."]
                        }},
                        "role_relevance": "Detailed assessment of how relevant the candidate's past roles and responsibilities are for this job.",
                        "recommendations": [
                            "First recommendation to improve resume or suitability.",
                            "Second recommendation...",
                            "Third recommendation..."
                        ]
                    }}
                    
                    IMPORTANT: Return ONLY the JSON object, with no additional text or explanation.
                """
                
                # Generate content with resume and prompt
                response = self.model.generate_content([prompt, uploaded_file])
                
                try:
                    # Parse the JSON response
                    analysis_data = json.loads(response.text)
                    results.append(ResumeAnalysis(**analysis_data))
                except json.JSONDecodeError as e:
                    print(f"Failed to parse JSON response for {filename}: {e}")
                    print(f"Raw response: {response.text[:500]}...")
                    results.append(None)
                except Exception as e:
                    print(f"Unexpected error processing {filename}: {e}")
                    results.append(None)
        
        except Exception as e:
            print(f"Error in analyze_resumes: {e}")
        
        return results