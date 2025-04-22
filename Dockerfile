FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies required for OpenCV, Java, and other packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libglib2.0-0 \
    build-essential \
    default-jre \
    wget \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install spaCy model
RUN pip install --no-cache-dir spacy && python -m spacy download en_core_web_sm

# Install NLTK data
RUN pip install --no-cache-dir nltk && \
    python -c "import nltk; nltk.download('cmudict'); nltk.download('vader_lexicon')"

# Copy requirements first (for better caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY . .

# Create upload directory
RUN mkdir -p uploads && chmod 777 uploads

# Expose port
EXPOSE 5000

# Set environment variables
ENV FLASK_APP=app.py
ENV PYTHONUNBUFFERED=1
ENV JAVA_HOME=/usr/lib/jvm/default-java

# Set the default command to run the application
ENTRYPOINT ["python", "app.py"]