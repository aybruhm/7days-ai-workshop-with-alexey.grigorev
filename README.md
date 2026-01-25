# 7 Days AI Workshop with Alexey Grigorev

## Description


## Author's Note

This project is part of the "7 Days AI Workshop with Alexey Grigorev". Some of the code and structure are different from the original workshop materials.

## Installation

Install dependencies using uv:

```bash
uv sync
```

### Configuration

To test intelligent chunking features, you need to provide an Anthropic LLM API key. Set the environment variable:

```bash
export ANTHROPIC_API_KEY=your_api_key_here
```

## Usage

### Download Repository Data

Run the following command to download and extract markdown files from specified repositories:

```bash
uv run -m src.read_repo
```

### Run Chunking Tests

Execute the manual chunking tests:

```bash
uv run -m src.tests.manual.02_test_chunking
```

### Run Retrieval Tests

Execute the manual retrieval tests:

```bash
uv run -m src.tests.manual.03_test_retrieval
```

### Run LLM Tools Tests

Execute the manual LLM tools tests:

```bash
uv run -m src.tests.manual.04_test_llm_tools
```

## Technical Choices

- **Async HTTP Requests**: Used `aiohttp` instead of `requests` for downloading ZIP files from GitHub to enable asynchronous operations and better performance.
- **File I/O**: Used `aiofiles` for extracting and saving files to JSON, allowing quick access to data even with poor internet connection.
- **LLM Provider**: Used Anthropic's LLM instead of OpenAI for intelligent chunking to leverage its capabilities.
- **Testing**: Created test examples under `src/tests/manual/` folder, runnable via the command above.

## Project Structure

- `src/`: Source code
  - `chunking.py`: Text chunking utilities
  - `retrieval.py`: Retrieval functionalities
  - `tools.py`: Tool definitions for LLMs
  - `llm.py`: LLM-related functionality
  - `read_repo.py`: Main script to download repository data
  - `http/zip_archives.py`: Utilities for handling ZIP archives
  - `static/archives`: Directory for saved ZIP files
    - `DataTalksClub_faq.json`: Example JSON data file
    - `evidentlyai_docs.json`: Example JSON data file
  - `utils/`: Utility modules
    - `archives.py`: Archive handling utilities
  - `tests/manual/`: Manual tests
    - `example.md`: Example markdown file with frontmatter
    - `01_test_frontmatter.py`: Frontmatter tests
    - `02_test_chunking.py`: Chunking tests
    - `03_test_retrieval.py`: Retrieval tests
    - `04_test_llm_tools.py`: LLM tools tests
  - `static/archives/`: Directory for saved JSON data
- `Makefile`: Build automation
- `pyproject.toml`: Project configuration
- `uv.lock`: Dependency lock file
