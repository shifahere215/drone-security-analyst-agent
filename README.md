# Drone Security Agent

An AI-powered drone security surveillance system built with YOLO11, ByteTrack, LangChain, and Groq. It automatically tracks objects, indexes them into a SQLite database, generates intelligent security alerts based on complex activities (like loitering), and provides an interactive web UI and conversational agent to query the surveillance data.

## Demo
![Drone Security Agent UI](assets/demo.png)

**Source Video**: [Sample Drone Surveillance Footage](https://youtu.be/qqQzU-q8S2o)

---

## 🏗️ Architectural Choices & Design Decisions

Building an automated surveillance pipeline requires balancing heavy computer vision workloads with real-time query capabilities. Here are the core architectural decisions:

1. **Decoupled Pipeline:**
   The project is heavily decoupled into distinct stages: Detection (`detect.py`), Indexing (`index.py`), and Analysis (`agent.py` & `query_agent.py`). This ensures that the heavy, time-consuming YOLO tracking only runs once, while the SQLite database and LLM queries can be run instantly and repeatedly.
   
2. **SQLite for Spatio-Temporal Indexing:**
   Instead of continuously parsing a massive `annotations.json` file, we index every tracked frame into a SQLite database (`frames.db`). This allows instant filtering by `class`, `time_start`, and `duration`, making the interactive LLM agent lightning-fast when querying "busiest time" or "longest visible object".

3. **Prompt Truncation Strategy:**
   Sending 500+ object tracks directly to an LLM will instantly hit context limits or Token-Per-Minute (TPM) limits (especially on free Groq tiers). Instead of sending raw frames, `agent.py` groups the data into high-level summaries and selectively truncates chronological events, ensuring the LLM receives maximum context with minimum token usage.

4. **Web Interface (Flask + Vanilla HTML/JS):**
   The frontend was intentionally kept lightweight using Flask and vanilla JavaScript with dynamic dark-mode styling. This avoids the heavy overhead of a React/Next.js bundle while still delivering an asynchronous, premium, and highly responsive user experience.

---

## 📊 System Architecture & Flow

### System Architecture
![System Architecture](assets/system_architecture.png)

### Data Pipeline Flowchart
![Data Pipeline](assets/data_pipeline_flowchart.png)

### Agent Decision Flow
![Agent Decision Flow](assets/agent_decision_flow.png)

### Component & File Mapping
![Component Map](assets/component_file_map.png)

---

## 🤖 AI Tools Integrated & Workflow Impact

This project was built with a deeply integrated AI stack, both in the codebase itself and during the development process:

- **Computer Vision (YOLO11 + ByteTrack):**
  Used `ultralytics` YOLO11 for state-of-the-art object detection and ByteTrack for cross-frame object tracking. This completely automates the extraction of human-readable data (bounding boxes, class labels, tracking IDs) from raw pixels.
  
- **Language Models (Llama-3.1-8b-instant via Groq):**
  The Llama-3.1 model drives the `query_agent.py` and `agent.py` scripts. By leveraging LangChain's routing and structured prompt engineering, the LLM translates natural language queries (e.g., "how many cars were there?") into structured JSON intents that interface directly with the SQLite database. Groq's LPU inference engine makes these responses near-instantaneous.
  
- **AI Coding Assistants (Development Workflow):**
  The entire architecture, debugging of the timestamp logic (manual frame counting to fix YOLO speed bugs), database indexing, and Flask UI design were iteratively pair-programmed using advanced agentic AI coding assistants. This exponentially sped up development, specifically when converting the raw tracking JSON output into a polished, queryable SQL schema and generating the modern frontend UI.

---

## 🌟 Bonus Enhancements

The following bonus features were implemented to provide extra analytical value:

1. **Video Summarization:**
   `summarize_video.py` generates a high-level natural language summary of the entire video session using the LLM, highlighting peak activity windows and the most significant tracks.
   
2. **Conversational Follow-up Q&A:**
   The `query_agent.py` and the Web UI chat panel support contextual follow-up questions. The agent maintains a rolling conversation history, allowing it to understand references like "tell me more about that person" or "what about the cars?".

---

## 🚀 Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/shifahere215/drone-security-agent.git
   cd drone-security-agent
   ```

2. **Set up a virtual environment:**
   ```bash
   python3 -m venv venv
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

## 🛠️ Running the Pipeline

### 1. Run Detection & Tracking
Place a `sample.mp4` video in the project root and run:
```bash
python detect.py sample.mp4
```
*This generates `annotations.json`. (Note: Detection may take a few minutes depending on your hardware).*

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

## 🧪 Testing
Run the comprehensive QA test suite to verify the data structure, index accuracy, and AI alert generation:
```bash
python test_agent.py -v
```
