from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

# Ensure NLTK resources are downloaded
nltk.download('vader_lexicon', quiet=True)

class ToneAnalyzer:
    # Define tone classifications
    TONE_CLASSIFICATIONS = {
        "very_positive": {"min": 0.75, "description": "Very enthusiastic and positive"},
        "positive": {"min": 0.25, "description": "Positive and engaging"},
        "neutral": {"min": -0.25, "description": "Balanced and measured"},
        "negative": {"min": -0.75, "description": "Somewhat negative or hesitant"},
        "very_negative": {"min": -1.0, "description": "Very negative or pessimistic"}
    }
    
    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()
    
    def analyze_tone(self, text):
        """Analyze the tone of the transcribed text"""
        
        # Get sentiment scores using VADER
        sentiment = self.sia.polarity_scores(text)
        
        # Determine tone category based on compound score
        compound_score = sentiment['compound']
        tone_category = None
        
        for category, values in sorted(self.TONE_CLASSIFICATIONS.items(), 
                                      key=lambda x: x[1]['min'], 
                                      reverse=True):
            if compound_score >= values['min']:
                tone_category = category
                break
        
        # Split the text into sentences for sentence-level analysis
        # Using a simple period-based split as NLTK sentence tokenizer might not be available
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        
        # Analyze each sentence
        sentence_analysis = []
        for sentence in sentences[:5]:  # Limit to first 5 sentences to avoid overloading the response
            if len(sentence) > 5:  # Only analyze meaningful sentences
                sentence_score = self.sia.polarity_scores(sentence)
                sentence_analysis.append({
                    "text": sentence,
                    "sentiment": sentence_score,
                    "tone": self.get_tone_for_score(sentence_score['compound'])
                })
        
        # Prepare results
        result = {
            "overall_sentiment": sentiment,
            "tone_category": tone_category,
            "tone_description": self.TONE_CLASSIFICATIONS[tone_category]['description'] if tone_category else "Unknown",
            "sentence_analysis": sentence_analysis,
            "interview_tone_tips": self.get_tone_tips(tone_category)
        }
        
        return result
    
    def get_tone_for_score(self, score):
        """Get tone category name based on compound score"""
        for category, values in sorted(self.TONE_CLASSIFICATIONS.items(), 
                                     key=lambda x: x[1]['min'], 
                                     reverse=True):
            if score >= values['min']:
                return category
        return "unknown"
    
    def get_tone_tips(self, tone_category):
        """Get tone-specific interview tips"""
        tips = {
            "very_positive": [
                "Your enthusiastic tone is excellent for showing passion, but ensure it sounds authentic.",
                "Balance high energy with moments of reflection to show thoughtfulness.",
                "Use your positive tone when discussing challenges to show resilience."
            ],
            "positive": [
                "Your positive tone creates a good impression. Maintain this energy throughout the interview.",
                "Use your engaging tone to build rapport with the interviewer.",
                "Your positive language helps convey confidence in your abilities."
            ],
            "neutral": [
                "Your balanced tone projects professionalism, but consider adding more enthusiasm when discussing achievements.",
                "While maintaining your measured approach, try to inject more passion when discussing why you want the role.",
                "Your neutral tone works well for complex topics, but vary your delivery to avoid sounding monotonous."
            ],
            "negative": [
                "Try to use more positive language when discussing your experiences and skills.",
                "Practice injecting more energy and enthusiasm into your delivery.",
                "Be mindful of using hesitant language that might undermine your confidence."
            ],
            "very_negative": [
                "Work on using more positive and confident language throughout your introduction.",
                "Practice your delivery to sound more enthusiastic about the opportunity.",
                "Avoid negative framing of past experiences, and focus on lessons learned and growth."
            ]
        }
        
        return tips.get(tone_category, ["Focus on clear and positive communication.", 
                                       "Practice your delivery to sound confident and engaged.",
                                       "Use varied tone to keep the listener engaged."])
