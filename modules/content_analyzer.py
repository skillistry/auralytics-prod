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
            
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-2.0-flash")
    
    def analyze_introduction(self, text, speech_analysis):
        """Analyze the introduction text with awareness of Indian English patterns"""
        
        # Use the formatted text if available
        formatted_text = speech_analysis.get("formatted_text", text)
        
        grammar_errors_str = ""
        if speech_analysis["grammar_errors"]:
            grammar_errors_str = "Grammar issues found (with consideration of Indian English):\n"
            for i, error in enumerate(speech_analysis["grammar_errors"][:10], 1):
                correction = f" (Suggested: {error['suggested_correction']})" if error['suggested_correction'] else ""
                grammar_errors_str += f"{i}. {error['message']} in '{error['context']}'{correction}\n"
        else:
            grammar_errors_str = "No significant grammar issues detected."
        
        # Include Indian English specific analysis if available
        indian_english_str = ""
        if "indian_english_issues" in speech_analysis and speech_analysis["indian_english_issues"]:
            indian_english_str = "Note: The following words show common Indian English pronunciation patterns:\n"
            words_list = list(speech_analysis["indian_english_issues"].keys())[:10]
            indian_english_str += ", ".join(words_list)
            indian_english_str += "\nThese are not errors but natural features of Indian English pronunciation."
        
        prompt = f"""
        Analyze the following job introduction based on these criteria:
        
        **Introduction:** 
        {formatted_text}

        **Speech Quality Analysis:**
        - Word Count: {speech_analysis["word_count"]} words
        - {grammar_errors_str}
        - {indian_english_str if indian_english_str else ""}

        **Evaluation Criteria (With Awareness of Indian English):** 
        1. **Word Count**: Check if it has at least 125 words.
        2. **Content Completeness**: Verify if it covers:
        - Who You Are (Name, profession, key expertise)
        - What You Do (Relevant skills and experience)
        - Why You're a Good Fit (How skills align with the role)
        - What You're Looking For (Enthusiasm for opportunity)
        3. **Grammar Check**: Identify grammatical mistakes with consideration of Indian English patterns.
        4. **Speech Clarity**: Evaluate with awareness that certain pronunciation patterns are standard in Indian English.
        
        **Report Format:** 
        - **Total Word Count**
        - **Criteria Met/Missing**
        - **Grammar Observations (sensitive to Indian English)**
        - **Speech Quality Assessment (with cultural awareness)**
        - **Suggestions for Improvement**
        """

        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            print(f"Error analyzing text: {e}")
            return "Could not analyze introduction text."
