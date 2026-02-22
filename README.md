# LangChain RAG Scaffold Pinecone + OpenAI

Example project implementing a RAG Retrieval Augmented Generation pipeline following official LangChain tutorials, using Pinecone as the vector store and OpenAI as the embeddings and LLM provider.

## Project Architecture

### Architecture and Components

The project is structured as a minimal scaffold with a single entry point and separated modules aligned with the tutorials.

- CLI and Orchestrator: src/main.py
  - Loads environment variables from .env using python-dotenv
  - Creates the vector store using Pinecone and OpenAI embeddings
  - Optionally runs the indexing pipeline
  - Executes the retrieval and generation pipeline in agent or chain mode

- RAG Implementation: src/chains/simple_chain.py
  - Indexing pipeline
    - WebBaseLoader for loading HTML content
    - RecursiveCharacterTextSplitter for chunking
    - PineconeVectorStore.add_documents for indexing documents
  - Retrieval and Generation
    - Agent mode using create_agent with a retrieve_context tool for tool calling
    - Chain mode using create_agent with a dynamic prompt for single pass context injection

- Prompts: src/prompts/prompt_templates.py
  - Minimal prompts aligned with official documentation examples

### Data Flow

1. Load retrieves a data source, by default the tutorial blog  
2. Split divides the content into chunks  
3. Store saves chunks into Pinecone  
4. Retrieve searches for relevant chunks based on the user query  
5. Generate the model produces an answer using the retrieved context  

## Getting Started

These instructions allow you to run a local development copy of the project for manual testing.

Important note on testing: no automated tests were executed against OpenAI due to API usage costs. The RAG pipeline structure, indexing process, and retrieval and generation flow were implemented and validated conceptually, and the scaffold is ready to run with valid API keys.

## Prerequisites

Before running the project, ensure you have:

- Python 3.12 or higher recommended  
- An OpenAI API key stored as OPENAI_API_KEY  
- A Pinecone API key stored as PINECONE_API_KEY  
- Git optional  

Verify Python version:

```powershell
python --version
```

## Installing

### 1 Create and activate a virtual environment

Create a local virtual environment and activate it.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2 Install dependencies

Install required packages including LangChain integrations and document loaders.

```powershell
pip install -r requirements.txt
```

### 3 Configure environment variables

Create a .env file and add your API keys.

```dotenv
OPENAI_API_KEY=your_real_api_key
PINECONE_API_KEY=your_real_api_key
```

Optional environment variables:

```dotenv
PINECONE_INDEX_NAME=langchain-test-index
CHAT_MODEL=gpt-4.1
EMBEDDING_MODEL=text-embedding-3-small
```

Important: the Pinecone index dimension must match the embedding model dimension. If you change EMBEDDING_MODEL, use a new PINECONE_INDEX_NAME to avoid dimension mismatch errors.

## Usage and Demo

### A Index and query in agent mode

This mode follows the RAG agent approach from the tutorial, where the model calls a retrieval tool to obtain context.

```powershell
python -m src.main --mode agent --query What is task decomposition?
```

### B Index and query in chain mode

This mode injects context through middleware in a single pass, typically faster.

```powershell
python -m src.main --mode chain --query What is task decomposition?
```

### C Skip indexing if already completed

```powershell
python -m src.main --skip-index --mode agent --query What is task decomposition?
```

## Running the Tests

There is currently no automated test suite included.

No real end to end automated tests were executed against OpenAI due to API usage costs.

### End to End Validation

Manual end to end validation includes:

- Connection to Pinecone  
- Embeddings generation using OpenAI  
- Document indexing and retrieval  
- Final model response grounded in retrieved context  

Example:

```powershell
python -m src.main --mode agent --query What is task decomposition?
```

## Built With

- Python  
- LangChain  
- OpenAI embeddings and chat model  
- Pinecone vector database  
- BeautifulSoup4 bs4 for HTML parsing  

## Authors

- Santiago Hurtado SantiagoHM20 Initial work