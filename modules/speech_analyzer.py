import spacy
import language_tool_python
from nltk.corpus import cmudict
from difflib import get_close_matches
import nltk
import requests
from bs4 import BeautifulSoup
import re
import time

# Ensure NLTK resources are downloaded
nltk.download('cmudict', quiet=True)

class SpeechAnalyzer:
    def __init__(self):
        # Initialize NLP components
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except:
            # If model is not installed, download it
            import subprocess
            import sys
            subprocess.call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
            self.nlp = spacy.load("en_core_web_sm")
        
        # Initialize language tool for grammar checking
        self.language_tool = language_tool_python.LanguageTool('en-US')
        
        # Load pronunciation dictionary
        self.prondict = cmudict.dict()
        
        # Cache for verified entities to reduce web requests
        self.verified_entities = set()
    
    def get_proper_nouns(self, text):
        """Extract proper nouns (names, places, etc.) to exclude from spelling mistakes."""
        doc = self.nlp(text)
        return {ent.text.lower() for ent in doc.ents}
    
    def verify_entity_online(self, entity):
        """Verify if an entity exists by searching online."""
        # Check cache first
        if entity.lower() in self.verified_entities:
            return True
            
        # Sanitize the entity for search
        search_term = entity.replace(" ", "+")
        
        try:
            # Search using a search engine
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
            response = requests.get(f"https://www.google.com/search?q={search_term}", headers=headers, timeout=5)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Check search results for exact matches
                search_results = soup.find_all('h3')
                for result in search_results:
                    if result.text and entity.lower() in result.text.lower():
                        self.verified_entities.add(entity.lower())
                        return True
                
                # Check if there are any search results at all
                if len(search_results) > 3:  # If we have several results, it's likely a real entity
                    self.verified_entities.add(entity.lower())
                    return True
            
            # Alternative method - check Wikipedia
            wiki_response = requests.get(f"https://en.wikipedia.org/wiki/{search_term.replace('+', '_')}", headers=headers, timeout=5)
            if wiki_response.status_code == 200:
                self.verified_entities.add(entity.lower())
                return True
                
            # Add delay to avoid being blocked
            time.sleep(0.5)
            
        except Exception as e:
            print(f"Error verifying entity online: {e}")
            # If verification fails, assume it might be valid to avoid false positives
            return True
            
        return False
    
    def check_grammar(self, text):
        """Check for grammatical mistakes in the transcribed text while intelligently handling proper nouns."""
        # Extract named entities from the text
        doc = self.nlp(text)
        named_entities = {ent.text: ent.label_ for ent in doc.ents}
        
        # Get additional proper nouns as a set for easy lookup
        proper_nouns = self.get_proper_nouns(text)
        
        # Common Indian English grammar patterns to exempt from error checking
        INDIAN_ENGLISH_GRAMMAR = [
            # Article omission
            (r'I am going to ([a-z]+)', 'article omission', 'common in Indian English'),
            
            # Verb tense patterns
            (r'I am having a', 'stative verb with progressive', 'common in Indian English'),
            (r'I was knowing', 'stative verb with progressive', 'common in Indian English'),
            
            # Question tag formation
            (r'(is|was|has|have|had|will).*isn\'t it\?', 'universal tag question', 'common in Indian English'),
            
            # Reduplication
            (r'([a-z]+)[ -]\1', 'reduplication', 'common intensifier in Indian English'),
        ]
            
        # Check grammar with language tool
        matches = self.language_tool.check(text)
        errors = []
        
        for match in matches:
            mistake_word = text[match.offset:match.offset+match.errorLength]
            
            # Skip certain error types that aren't relevant for speech
            if match.ruleId in ["UPPERCASE_SENTENCE_START", "COMMA_PARENTHESIS_WHITESPACE", 
                               "EN_QUOTES", "WHITESPACE_RULE"]:
                continue
                
            # Skip spelling errors for named entities by checking online
            if match.ruleId == "MORFOLOGIK_RULE_EN_US":
                # Check if it's already identified as a named entity
                if mistake_word.lower() in proper_nouns:
                    continue

                # For potential multi-word entities, extract the full phrase
                context_start = max(0, match.offset - 20)
                context_end = min(len(text), match.offset + match.errorLength + 20)
                context = text[context_start:context_end]
                
                # Check if this is an Indian English pattern that should be allowed
                is_indian_pattern = False
                for pattern, pattern_name, explanation in INDIAN_ENGLISH_GRAMMAR:
                    if re.search(pattern, context, re.IGNORECASE):
                        # This is a recognized Indian English pattern - don't flag as error
                        is_indian_pattern = True
                        break
                        
                if is_indian_pattern:
                    continue
                
                # Try to extract potential entity (capitalized words)
                potential_entity = re.search(r'\b([A-Z][a-z]+(?: [A-Z][a-z]+)*)\b', context)
                if potential_entity:
                    entity = potential_entity.group(0)
                    # Verify if this is a real entity by searching online
                    if self.verify_entity_online(entity):
                        # Add to our proper nouns list for future reference
                        proper_nouns.add(entity.lower())
                        continue
            
            # Skip comma-related errors (not relevant for speech)
            if "comma" in match.ruleId.lower():
                continue
                
            errors.append({
                "error": match.ruleId,
                "message": match.message,
                "context": mistake_word,
                "suggested_correction": match.replacements[0] if match.replacements else None
            })
        
        return errors
    
    def get_closest_phoneme(self, word):
        """Find the closest matching phoneme in CMU Pronouncing Dictionary."""
        word_lower = word.lower()
        if word_lower in self.prondict:
            return self.prondict[word_lower]  # Exact match
        # Get words with close phonetic similarity
        close_matches = get_close_matches(word_lower, self.prondict.keys(), n=1, cutoff=0.8)
        if close_matches:
            return self.prondict[close_matches[0]]  # Return closest phoneme
        return None
    
    def check_pronunciation(self, text):
        """Check pronunciation mistakes using phoneme matching."""
        words = text.split()
        phoneme_errors = {}
        proper_nouns = self.get_proper_nouns(text)
        
        for word in words:
            # Skip very short words, punctuation, and known proper nouns
            if len(word) <= 2 or not word.isalpha() or word.lower() in proper_nouns:
                continue
                
            phoneme = self.get_closest_phoneme(word)
            if phoneme is None:
                # Check if this might be a proper noun before marking as error
                if word[0].isupper() and self.verify_entity_online(word):
                    continue
                phoneme_errors[word] = "Pronunciation not found in dictionary"
        
        return phoneme_errors
    
    def count_words(self, text):
        """Count number of words in text."""
        if not text:
            return 0
        return len(text.split())
    
    # Add a new dictionary of common Indian English pronunciation patterns
    INDIAN_ENGLISH_PATTERNS = {
        # Consonant substitutions
        "v": "w",  # e.g., "very" might be pronounced as "wery"
        "w": "v",  # e.g., "wait" might be pronounced as "vait"
        "th": "d",  # e.g., "the" might be pronounced as "de"
        "t": "t̪",  # dental 't' instead of alveolar 't'
        
        # Vowel modifications
        "æ": "ə",  # e.g., "bat" might be pronounced closer to "but"
        "ɒ": "ɑː",  # e.g., "pot" might be pronounced as "paat"
        
        # Word-final consonant handling
        "ing": "in",  # e.g., "going" might be pronounced as "goin"
    }
    
    def check_indian_english_pronunciation(self, word):
        """Check if a word contains Indian English pronunciation patterns."""
        word_lower = word.lower()
        potential_issues = []
        
        for pattern, replacement in self.INDIAN_ENGLISH_PATTERNS.items():
            if pattern in word_lower:
                potential_issues.append({
                    "pattern": pattern,
                    "standard": f"{pattern} sound",
                    "indian_variant": f"{replacement} sound"
                })
                
        return potential_issues if potential_issues else None
    
    def analyze_speech_quality(self, text):
        """Analyze speech quality including grammar and pronunciation."""
        word_count = self.count_words(text)
        grammar_errors = self.check_grammar(text)
        pronunciation_issues = self.check_pronunciation(text)
        
        # Add Indian English specific pronunciation check
        indian_english_issues = {}
        for word in text.split():
            if len(word) <= 2 or not word.isalpha():
                continue
                
            issues = self.check_indian_english_pronunciation(word)
            if issues:
                indian_english_issues[word] = issues
        
        # Format the text with proper capitalization and punctuation
        formatted_text = self.format_transcribed_text(text)
        
        return {
            "word_count": word_count,
            "grammar_errors": grammar_errors,
            "pronunciation_issues": pronunciation_issues,
            "indian_english_issues": indian_english_issues,
            "formatted_text": formatted_text
        }
    
    def format_transcribed_text(self, text):
        """Format transcribed text with proper capitalization and punctuation."""
        if not text:
            return text
            
        # Split text into sentences (assuming periods already exist)
        sentences = text.split('.')
        formatted_sentences = []
        
        for sentence in sentences:
            # Skip empty sentences
            if not sentence.strip():
                continue
                
            # Capitalize first letter
            sentence = sentence.strip()
            if sentence:
                sentence = sentence[0].upper() + sentence[1:]
                
            # Add proper spacing after commas
            sentence = re.sub(r',\s*', ', ', sentence)
            
            # Ensure proper spacing between words
            sentence = re.sub(r'\s+', ' ', sentence)
            
            formatted_sentences.append(sentence)
            
        # Join sentences with periods and spaces
        return '. '.join(formatted_sentences)
