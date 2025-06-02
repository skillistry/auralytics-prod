from flask import Flask, request, jsonify
import os
from dotenv import load_dotenv
from werkzeug.utils import secure_filename

# Import modules
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'modules'))
from modules import (
    AudioProcessor,
    VideoAnalyzer,
    SpeechAnalyzer,
    ContentAnalyzer,
    ResumeAnalyzer
)

# Import utilities
from utils import (
    allowed_video_file,
    allowed_resume_file,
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
speech_analyzer = SpeechAnalyzer(api_key=app.config['GEMINI_API_KEY'])
content_analyzer = ContentAnalyzer(api_key=app.config['GEMINI_API_KEY'])
resume_analyzer = ResumeAnalyzer(api_key=app.config['GEMINI_API_KEY'])

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video part in the request'}), 400
    
    file = request.files['video']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_video_file(file.filename):
        # Generate unique filename
        unique_filename = generate_unique_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Save the uploaded video
        file.save(file_path)
        audio_path = None
        
        # Process the video
        try:
            # Extract audio from video
            audio_path = AudioProcessor.extract_audio(file_path)
            if not audio_path:
                return jsonify({'error': 'Failed to extract audio from video'}), 500
            
            # Analyze emotions for confidence score
            emotion_analysis = VideoAnalyzer.analyze_emotions(file_path)
            
            # If no faces were detected, immediately return with an error message
            # without proceeding with speech or content analysis
            if "error" in emotion_analysis:
                return jsonify({'error': emotion_analysis["error"]}), 400
            
            # Only proceed with speech and content analysis if faces were detected
            # Analyze speech quality (grammar, pronunciation)
            speech_analysis = speech_analyzer.analyze_audio(audio_path)
            
            # Get content analysis of the introduction with speech quality information
            content_analysis = content_analyzer.analyze_content(speech_analysis.formatted_text)
            
            # Compile final result
            result = {
                'video_id': os.path.splitext(unique_filename)[0],
                'transcription': speech_analysis.formatted_text,
                'confidence_analysis': emotion_analysis,
                'speech_analysis': speech_analysis.pronunciation_issues,
                'content_analysis': content_analysis
            }
            
            return jsonify(result), 200
            
        except Exception as e:
            return jsonify({'error': f'Error processing video: {str(e)}'}), 500
        
        finally:
            # Clean up temporary files in all cases
            if audio_path:
                cleanup_temp_files([audio_path])
    
    return jsonify({'error': 'File type not allowed'}), 400

@app.route('/resume-analysis', methods=['POST'])
def upload_resume():
    """
    Analyze resume(s) against a job description
    
    Expects:
    - 'resumes': One or more PDF files
    - 'job_description': Text string with job details
    
    Returns JSON with analysis results for each resume
    """
    if 'resumes' not in request.files or 'job_description' not in request.form:
        return jsonify({'error': 'Missing resumes or job description'}), 400
    
    files = request.files.getlist('resumes')
    job_description = request.form['job_description']
    
    # Validate and save files
    valid_files = []
    file_paths = []
    
    for file in files:
        if file and file.filename and allowed_resume_file(file.filename):
            unique_filename = generate_unique_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(file_path)
            file_paths.append(file_path)
            valid_files.append({
                'original_name': file.filename,
                'path': file_path,
                'id': os.path.splitext(unique_filename)[0]
            })
    
    if not valid_files:
        return jsonify({'error': 'No valid PDF files uploaded'}), 400
    
    try:
        # Analyze the resumes against the job description
        analyses = resume_analyzer.analyze_resumes(
            resume_paths=[f['path'] for f in valid_files],
            job_description=job_description
        )
        
        # Compile results for each resume
        results = []
        for i, analysis in enumerate(analyses):
            if analysis:
                results.append({
                    'resume_id': valid_files[i]['id'],
                    'original_filename': valid_files[i]['original_name'],
                    'analysis': analysis.dict()
                })
            else:
                results.append({
                    'resume_id': valid_files[i]['id'],
                    'original_filename': valid_files[i]['original_name'],
                    'analysis': {
                        'error': 'Failed to analyze this resume'
                    }
                })
        
        return jsonify({'results': results}), 200
        
    except Exception as e:
        return jsonify({'error': f'Error analyzing resumes: {str(e)}'}), 500
    
    finally:
        # Clean up temporary files
        cleanup_temp_files(file_paths)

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
