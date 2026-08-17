# SIH

A Python-based project developed for the **AICTE AI integration**. The repository contains utilities for processing, extracting, structuring, and serving information from documents.

## Features

* Document and chapter extraction
* Text chunking and processing
* Glossary and definition extraction
* Structured JSON data generation
* Data ingestion utilities
* Local serving/API support
* Built with Python

## Project Structure

```text
sih/
├── abbreviations.json
├── definitions.json
├── c1_chunks.json
├── annexture_extract.py
├── batch_extract.py
├── chapter_extractor.py
├── extract_glossary.py
├── ingest.py
├── serve.py
├── structure_template.py
├── requirements.txt
├── pyproject.toml
├── uv.lock
└── test.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Atharvainc/sih.git
cd sih
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If you use `uv`, you can also install the project dependencies with:

```bash
uv sync
```

## Usage

The repository contains separate scripts for different processing tasks.

For example:

```bash
python ingest.py
```

Other utilities can be run similarly:

```bash
python chapter_extractor.py
python extract_glossary.py
python annexture_extract.py
python batch_extract.py
```

Check the individual scripts for available options and configuration.

## Data

The project includes structured JSON files generated or used during the processing pipeline:

* `abbreviations.json` — extracted abbreviations
* `definitions.json` — extracted definitions
* `c1_chunks.json` — processed text chunks

## Tech Stack

* Python
* JSON
* Document and text processing
* `uv` / `pip` for dependency management

## Contributing

Contributions, improvements, and suggestions are welcome.

1. Fork the repository
2. Create a new branch
3. Make your changes
4. Commit your changes
5. Open a pull request

## License

This project is currently developed as part of the **Smart India Hackathon (SIH)**. Add an appropriate open-source license if the project is intended to be publicly distributed.

## Team

Developed by **inclikes69** for the Smart India Hackathon.

---

