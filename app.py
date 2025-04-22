from flask import Flask, request, jsonify
import os
from dotenv import load_dotenv

# Import modules
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'modules'))
from modules import (
    AudioProcessor,
    VideoAnalyzer,
    SpeechAnalyzer,
    ToneAnalyzer,
    ContentAnalyzer
)

# Import utilities
from utils import (
    allowed_file,
    generate_unique_filename,
    ensure_dir_exists,
    cleanup_temp_files
)

# Load environment variables
load_dotenv()

# Create Flask application
app = Flask(__name__)

# Configure application settings
app.config['UPLOAD_FOLDER'] = os.getenv('UPLOAD_FOLDER', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('MAX_CONTENT_LENGTH', 55 * 1024 * 1024))  # 55MB max upload
app.config['GEMINI_API_KEY'] = os.getenv('GEMINI_API_KEY')

# Ensure upload directory exists
ensure_dir_exists(app.config['UPLOAD_FOLDER'])

# Initialize analyzers
speech_analyzer = SpeechAnalyzer()
tone_analyzer = ToneAnalyzer()
content_analyzer = ContentAnalyzer(api_key=app.config['GEMINI_API_KEY'])

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video part in the request'}), 400
    
    file = request.files['video']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        # Generate unique filename
        unique_filename = generate_unique_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Save the uploaded video
        file.save(file_path)
        
        # Process the video
        try:
            # Extract audio from video
            audio_path = AudioProcessor.extract_audio(file_path)
            if not audio_path:
                return jsonify({'error': 'Failed to extract audio from video'}), 500
            
            # Transcribe audio to text
            transcribed_text = AudioProcessor.transcribe_audio(audio_path)
            
            # Analyze emotions for confidence score
            emotion_analysis = VideoAnalyzer.analyze_emotions(file_path)
            if "error" in emotion_analysis:
                return jsonify({'error': emotion_analysis["error"]}), 500
            
            # Analyze tone of the transcribed text
            tone_analysis = tone_analyzer.analyze_tone(transcribed_text)
            
            # Analyze speech quality (grammar, pronunciation)
            speech_analysis = speech_analyzer.analyze_speech_quality(transcribed_text)
            
            # Get content analysis of the introduction with speech quality information
            content_analysis = content_analyzer.analyze_introduction(transcribed_text, speech_analysis)
            
            # Compile final result
            result = {
                'video_id': os.path.splitext(unique_filename)[0],
                'transcription': transcribed_text,
                'confidence_analysis': emotion_analysis,
                'tone_analysis': tone_analysis,
                'speech_analysis': speech_analysis,
                'content_analysis': content_analysis
            }
            
            # Clean up temporary files
            cleanup_temp_files([audio_path])
                
            return jsonify(result), 200
            
        except Exception as e:
            return jsonify({'error': f'Error processing video: {str(e)}'}), 500
    
    return jsonify({'error': 'File type not allowed'}), 400

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'ok'}), 200

# Enable CORS for development
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE')
    return response

if __name__ == '__main__':
    server_port = os.environ.get('PORT', '8080')
    app.run(debug=False, port=server_port, host='0.0.0.0')
