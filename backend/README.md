# \# DataForgeAI Backend

# 

# The backend for DataForgeAI, an AI-powered data processing application built with FastAPI, LangGraph, and Python.

# 

# \## Prerequisites

# 

# \- Python 3.13+

# \- \[uv](https://docs.astral.sh/uv/)

# 

# \## Setup

# 

# Navigate to the backend directory:

# 

# ```bash

# cd backend

# ```

# 

# Install dependencies:

# 

# ```bash

# uv sync

# ```

# 

# \## Environment Variables

# 

# Create a `.env` file inside the `backend/` directory and configure the API keys required by the application.

# 

# Never commit your `.env` file or expose API keys publicly.

# 

# \## Run the Development Server

# 

# ```bash

# uv run uvicorn main:app --reload --port 8000

# ```

# 

# The backend will be available at:

# 

# \- API: http://localhost:8000

# \- API documentation: http://localhost:8000/docs

# 

# \## Project Structure

# 

# ```text

# backend/

# ├── app/

# │   ├── agents/

# │   ├── api/

# │   ├── core/

# │   ├── graph/

# │   ├── models/

# │   ├── prompts/

# │   └── tools/

# ├── main.py

# ├── pyproject.toml

# ├── requirements.txt

# └── uv.lock

# ```

