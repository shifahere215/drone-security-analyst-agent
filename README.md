# Drone Security Agent

An AI-powered drone security surveillance system built with YOLO11, ByteTrack, LangChain, and Groq. It automatically tracks objects, indexes them into a SQLite database, generates intelligent security alerts based on complex activities (like loitering), and provides an interactive web UI and conversational agent to query the surveillance data.

## Features
- **Object Detection & Tracking:** Uses YOLO11 and ByteTrack to track vehicles, persons, and objects.
- **SQL Indexing:** Automatically builds a searchable frame-by-frame index in SQLite.
- **AI Agent Summarization:** Uses `llama-3.1-8b-instant` via Groq to identify suspicious activity (loitering, late-night activity).
- **Conversational Q&A Agent:** Ask natural language questions like *"how many cars were there?"* or *"when was it busiest?"* and get instant answers.
- **Interactive Web Dashboard:** A beautiful Flask-powered dark mode UI to view alerts, query the agent, and see live tracking stats.

## Demo
![Drone Security Agent UI](assets/demo.png)

**Source Video**: [Sample Drone Surveillance Footage](https://youtu.be/qqQzU-q8S2o)

## Installation

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd drone-security-agent
   ```

2. **Set up a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set your Groq API Key:**
   Create a `.env` file in the root directory and add:
   ```env
   GROQ_API_KEY=your_api_key_here
   ```

## Usage

### 1. Run Detection & Tracking
Place a `sample.mp4` video in the project root and run:
```bash
python detect.py sample.mp4
```
*This generates `annotations.json`.*

### 2. Build the Index
Build the SQLite database from the tracking data:
```bash
python index.py build annotations.json frames.db
```

### 3. Generate Security Alerts & Summary
```bash
python agent.py annotations.json > alerts.txt
python summarize_video.py annotations.json summary.txt
```

### 4. Interactive Command-Line Agent
Query the surveillance data naturally from your terminal:
```bash
python query_agent.py
```
*Example queries: "how many cars were there?", "what was visible the longest?", "show all persons"*

### 5. Start the Web UI
Launch the interactive dashboard:
```bash
python app.py
```
Open your browser and navigate to `http://localhost:5000`.

## Testing
Run the comprehensive QA test suite:
```bash
python test_agent.py -v
```
