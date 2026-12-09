# Ask Harsha API

A RAG chatbot backend that answers questions about Harsha's work, education, skills and projects, using only the Markdown files in `knowledge/`.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your OPENAI_API_KEY
pytest
```
