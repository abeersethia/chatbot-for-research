# Chatbot for Research

A RAG-powered chatbot that lets you ask questions about research papers. Index a PDF into Pinecone, then chat through a Streamlit UI or the command line — answers are grounded in retrieved paper sections with source citations.

**Repository:** [github.com/abeersethia/chatbot-for-research](https://github.com/abeersethia/chatbot-for-research)

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## Features

- PDF text extraction with automatic section detection (Abstract, Introduction, Methods, etc.)
- Recursive text chunking with overlap for better retrieval context
- Semantic search using HuggingFace embeddings (`all-MiniLM-L6-v2`)
- Vector storage and retrieval via Pinecone
- Conversational Q&A powered by `Qwen/Qwen2.5-7B-Instruct`
- Streamlit web UI and interactive CLI
- Source citations with section names and relevance scores

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/abeersethia/chatbot-for-research.git
cd chatbot-for-research

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
```

Add your keys to `.env`:

```env
HF_TOKEN=your_huggingface_token_here
PINECONE_API_KEY=your_pinecone_api_key_here
```

- HuggingFace token: https://huggingface.co/settings/tokens
- Pinecone API key: https://www.pinecone.io/

### 3. Index a research paper

```bash
# Index the bundled YOLO sample paper
python main.py

# Or index a different PDF
python main.py --pdf data/pdfs/Medical.pdf --name Medical
```

### 4. Start chatting

**Web UI:**
```bash
streamlit run app.py
```

**CLI:**
```bash
python chat_interface.py
```

CLI commands: `exit`, `history`, `clear`, `sources`, `help`

## How It Works

```
PDF → Extract & Section → Chunk → Embed → Pinecone
                                              ↓
User Query → Embed → Similarity Search → LLM → Answer + Citations
```

1. **Extract** — PyMuPDF pulls text from the PDF and groups it into sections.
2. **Chunk** — Sections are split into 1000-character chunks with 200-character overlap.
3. **Embed** — Each chunk is converted to a 384-dimensional vector via HuggingFace.
4. **Store** — Embeddings and metadata are uploaded to a Pinecone index.
5. **Retrieve** — User queries are embedded and matched against stored chunks (top-K).
6. **Generate** — Retrieved context and the question are sent to the LLM for an answer.

## Project Structure

```
chatbot-for-research/
├── app.py                    # Streamlit web interface
├── chat_interface.py         # CLI chat interface
├── chatbot.py                # RAG chatbot core
├── main.py                   # PDF indexing pipeline
├── paths.py                  # Project paths and .env loading
├── pdf_extractor.py          # PDF extraction and section detection
├── text_chunker.py           # Recursive text chunking
├── embedding_generator.py    # HuggingFace embedding generation
├── vector_store.py           # Pinecone operations
├── test_chat.py              # Sample query tests
├── data/pdfs/                  # Sample PDFs (YOLO.pdf, Medical.pdf)
├── assets/demo.mp4             # Demo video
├── requirements.txt
├── .env.example
└── README.md
```

## Configuration

Default settings used across the pipeline:

| Setting | Default | Location |
|---------|---------|----------|
| Chunk size | 1000 chars | `main.py` |
| Chunk overlap | 200 chars | `main.py` |
| Min section words | 75 | `main.py` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | `embedding_generator.py` |
| LLM | `Qwen/Qwen2.5-7B-Instruct` | `chatbot.py`, `app.py` |
| Pinecone index | `research-paper-embeddings` | `main.py`, `chatbot.py` |
| Top-K retrieval | 5 | `chatbot.py` |

### Programmatic usage

```python
from chatbot import create_chatbot

chatbot = create_chatbot(
    index_name="research-paper-embeddings",
    llm_model="Qwen/Qwen2.5-7B-Instruct",
    top_k=5,
)

result = chatbot.chat("What is the main contribution of this paper?")
print(result["answer"])

for source in result["sources"]:
    print(f"{source['section']} — score: {source['score']:.3f}")
```

## Example Questions

- What is the main contribution of this paper?
- How does the proposed method work?
- What datasets were used in the experiments?
- What are the key results and findings?
- What are the limitations mentioned?

## Troubleshooting

| Error | Fix |
|-------|-----|
| `HF_TOKEN not found` | Create `.env` with a valid HuggingFace token |
| `PINECONE_API_KEY not found` | Add your Pinecone key to `.env` |
| Model not available | Try an alternative LLM from the configuration table |
| Slow responses | Lower `top_k`, use a smaller model, or reduce `max_tokens` |
| PDF not found | Place PDFs in `data/pdfs/` or pass `--pdf <path>` to `main.py` |

## Roadmap

- [ ] Multi-document support
- [ ] Chat history persistence
- [ ] PDF upload directly in the Streamlit UI
- [ ] Support for figures and tables
- [ ] REST API endpoint

## Author

**Abeer Sethia** — [@abeersethia](https://github.com/abeersethia)

## License

MIT License

## Acknowledgments

- [HuggingFace](https://huggingface.co/) for embeddings and LLM inference
- [Pinecone](https://www.pinecone.io/) for vector storage
- [PyMuPDF](https://pymupdf.readthedocs.io/) for PDF processing
- [Streamlit](https://streamlit.io/) for the web interface
