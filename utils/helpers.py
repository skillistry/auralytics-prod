import os
from werkzeug.utils import secure_filename
import uuid
import re

def allowed_video_file(filename):
    """Check if uploaded file has an allowed video extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'mp4', 'mov', 'avi', 'webm'}

def allowed_resume_file(filename):
    """Check if uploaded file has an allowed resume extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'pdf'}

def generate_unique_filename(filename):
    """Generate a unique filename for uploaded files"""
    filename = secure_filename(filename)
    return f"{uuid.uuid4()}_{filename}"

def ensure_dir_exists(directory):
    """Ensure that a directory exists, creating it if necessary"""
    os.makedirs(directory, exist_ok=True)
    
def cleanup_temp_files(file_paths):
    """Clean up temporary files"""
    for file_path in file_paths:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception as e:
            print(f"Error cleaning up file {file_path}: {e}")

def format_transcribed_text(text):
    """
    Format transcribed text with proper capitalization, punctuation and spacing.
    Especially useful for speech-to-text outputs.
    """
    if not text:
        return text
        
    # Add periods if the text doesn't end with punctuation
    if text and text[-1] not in ['.', '!', '?']:
        text += '.'
        
    # Add space after punctuation if missing
    text = re.sub(r'([.!?,;:])([^\s])', r'\1 \2', text)
    
    # Split into sentences using punctuation
    sentences = re.split(r'(?<=[.!?])\s+', text)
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
        
        # Fix spacing issues
        sentence = re.sub(r'\s+', ' ', sentence)
        
        formatted_sentences.append(sentence)
        
    # Join sentences
    formatted_text = ' '.join(formatted_sentences)
    
    # Fix common transcription formatting issues
    formatted_text = re.sub(r'\bi\b', 'I', formatted_text)  # Capitalize 'I'
    formatted_text = re.sub(r'\s+', ' ', formatted_text)    # Remove excess spaces
    
    return formatted_text
