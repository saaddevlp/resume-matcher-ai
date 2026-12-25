# Resume Matcher AI

A Python project for building a reproducible AI-based resume matching system.

## Features

- Generates 300 synthetic candidates.
- Generates 60 synthetic job postings.
- Generates 1,200 application outcomes.
- Uses a fixed random seed for reproducibility.
- Saves datasets in JSONL format.
- Includes automated tests.

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -e ".[dev]"
pip install -r requirements.txt
```

## Generate Synthetic Data

```bash
python src/matcher/data_gen.py
```

## Run Tests

```bash
pytest -v
```

## Data Privacy

All generated records are synthetic and intended for development and testing. They do not represent real job applicants.