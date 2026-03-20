# Action Figure Identifier

An AI-powered tool that identifies vintage action figures from photos using vision models and an agent-based architecture.

## Architecture

```
Phase 1 (current): Photo → Vision Model → Structured Attributes → Search Tool
Phase 2 (next):     + Knowledge Base (RAG with ChromaDB)
Phase 3:            + Agent Loop (reason → act → observe → refine)
Phase 4:            + Memory & Collection Persistence
```

## Setup

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) installed and running
- A USB webcam (optional — can also load images from `./photos/`)

### Install Ollama + LLaVA

```bash
# Install Ollama (if not already)
brew install ollama

# Start the Ollama server
ollama serve

# Pull the LLaVA vision model (in a separate terminal)
ollama pull llava:13b
```

### Install Python Dependencies

```bash
cd figure-id
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Usage

```bash
# Capture from webcam and analyze
python main.py --capture

# Analyze an existing image
python main.py --image ./photos/my_figure.jpg

# Analyze all images in a folder
python main.py --batch ./photos/
```

## Project Structure

```
figure-id/
├── main.py              # CLI entry point
├── capture.py           # Webcam + file input
├── vision.py            # Vision model abstraction (Ollama / Bedrock)
├── tools.py             # Tool definitions (search, etc.)
├── schemas.py           # Pydantic models for structured output
├── config.py            # Provider config and settings
├── requirements.txt
├── photos/              # Drop images here for analysis
└── results/             # JSON output per figure
```
