# 7 Days AI Workshop with Alexey Grigorev

## Description

This project demonstrates intelligent chunking, retrieval, and interaction with large language models (LLMs) using Anthropic's API. It includes tools for downloading repository data, chunking text, retrieving relevant information, and evaluating LLM responses.

In a nutshell, the project allows you to:

- Download and extract markdown files from specified GitHub repositories.
- Chunk the text intelligently using an Anthropic LLM.
- Retrieve relevant chunks based on user queries.
- Interact with the data using a Streamlit chat interface.

### Definitions

- Chunking: The process of breaking down large text documents into smaller, manageable pieces (chunks) for easier processing and retrieval.
- Retrieval: The process of finding and returning relevant chunks of text based on a user's query.
- LLM Tools: Tools that leverage large language models to perform specific tasks, such as answering questions or generating text.
- Evaluation: The process of assessing the quality of LLM responses using predefined criteria.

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

### Run Evaluation Tests

Execute the evaluation tests:

```bash
uv run -m src.tests.manual.05_test_llm_evaluation
```

### Run the Chat UI

Launch the Streamlit chat interface:

```bash
uv run streamlit run src/ui.py
```

## Technical Choices

- **Async HTTP Requests**: Used `aiohttp` instead of `requests` for downloading ZIP files from GitHub to enable asynchronous operations and better performance.
- **File I/O**: Used `aiofiles` for extracting and saving files to JSON, allowing quick access to data even with poor internet connection.
- **LLM Provider**: Used Anthropic's LLM instead of OpenAI for intelligent chunking to leverage its capabilities.
- **Testing**: Created test examples under `src/tests/manual/` folder, runnable via the command above.

## Project Structure

- `src/`: Source code
  - `agents.py`: Agent definitions
  - `chunking.py`: Text chunking utilities
  - `evaluation.py`: Evaluation definitions (llm as a judge)
  - `llm.py`: LLM-related functionality
  - `logging.py`: Logging utilities
  - `read_repo.py`: Main script to download repository data
  - `retrieval.py`: Retrieval functionalities
  - `tools.py`: Tool definitions for LLMs
  - `types.py`: Pydantic types definitions
  - `ui.py`: Streamlit user interface
  - `http/zip_archives.py`: Utilities for handling ZIP archives
  - `logs/*.json`: Log files based on agent interactions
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
    - `05_test_llm_evaluation.py`: LLM evaluation tests
  - `static/archives/`: Directory for saved JSON data
- `Makefile`: Build automation
- `pyproject.toml`: Project configuration
- `uv.lock`: Dependency lock file
