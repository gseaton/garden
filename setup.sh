#!/bin/bash

echo "🔧 Creating virtual environment (.venv)..."
python3 -m venv .venv

echo "📦 Activating virtual environment..."
source .venv/bin/activate

echo "⬆️ Ensuring pip, setuptools, and wheel are up-to-date..."
python -m ensurepip --upgrade
pip install --upgrade pip setuptools wheel

echo "📄 Installing project dependencies..."
pip install fastapi uvicorn jinja2 torch langchain transformers faiss-cpu sentence-transformers

echo "✅ Environment setup complete."
echo "👉 To activate the environment later, run: source .venv/bin/activate"


