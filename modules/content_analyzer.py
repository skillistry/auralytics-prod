import google.generativeai as genai
import os
from dotenv import load_dotenv

class ContentAnalyzer:
    def __init__(self, api_key=None):
        # Use provided API key or load from environment
        if api_key is None:
            load_dotenv()
            api_key = os.getenv("GEMINI_API_KEY")
            
        if not api_key:
            raise ValueError("Gemini API key is required")
            
        # Configure the generation settings
        self.generation_config = {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 64,
            "max_output_tokens": 65536,
            "response_mime_type": "application/json",
        }

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(
            model_name="gemini-2.5-flash-preview-04-17",
            generation_config=self.generation_config,
            system_instruction="You are a helpful assistant that provides detailed analysis and suggestions for improvement based on the provided text. You should be aware of cultural and linguistic nuances."
        )
    
    def analyze_content(self, text):
        """Analyze the content and return evaluation as structured JSON."""
        
        word_count = len(text.split())

        prompt = f"""
        Analyze the following content for its effectiveness. The content may be spoken or written. Use the evaluation criteria below and return the response strictly in the JSON format provided.

        ---
        **Content to Analyze:**  
        {text}

        **Speech Quality Analysis:**  
        - Word Count: {word_count} words

        ---
        **Evaluation Criteria:**
        - Clarity: Is the content clear and easy to understand?
        - Engagement: Does the content engage the audience effectively?
        - Structure: Is the content well-organized and coherent?
        - Grammar: Are there any grammatical errors?
        - Tone:
            - Sentiment Score (range -1 to 1): Analyze the emotional tone. 
                - -1 = strongly negative  
                - 0 = neutral  
                - 1 = strongly positive  
            - Appropriateness: Is the tone suitable for the intended audience? Provide a brief explanation.
        - Relevance: Is the content relevant to the topic?
        - Suggestions: Provide specific, actionable suggestions for improving the content.

        ---
        **Output Format (JSON):**

        {{
            "word_count": <integer>,
            "clarity": "<string>",
            "engagement": "<string>",
            "structure": "<string>",
            "grammar": [
                {{
                    "issue": "<string>"
                    "correction": "<string>"
                }}
            ],
            "tone": {{
                "score": <float>,
                "appropriateness": "<string>"
            }},
            "relevance": "<string>",
            "suggestions": "<string>"
        }}

        ---
        IMPORTANT: Return only the JSON object. Do not include any extra text or explanation.

        ---
        **NOTE**:
        If content is too short to analyze, return a JSON object with the following values:
        {{
            "word_count": <integer>,
            "clarity": "N/A",
            "engagement": "N/A",
            "structure": "N/A",
            "grammar": [],
            "tone": {{
                "score": 0.0,
                "appropriateness": "Content too short to analyze."
            }},
            "relevance": "N/A",
            "suggestions": "Content too short to analyze."
        }}
        If there are no grammar issues, return an empty array for the grammar field.
        """

        try:
            response = self.model.generate_content(prompt)
            import json
            return json.loads(response.text)
        except Exception as e:
            print(f"Error analyzing text: {e}")
            return {
                "word_count": word_count,
                "clarity": "N/A",
                "engagement": "N/A",
                "structure": "N/A",
                "tone": {
                    "score": 0.0,
                    "appropriateness": "Could not evaluate tone due to an error."
                },
                "relevance": "N/A",
                "suggestions": "Could not analyze the content due to an internal error."
            }
