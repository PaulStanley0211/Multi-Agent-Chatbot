# Multi-Agent Chatbot

A conversational AI application built with LangGraph that intelligently routes user queries between a **RAG (Retrieval-Augmented Generation) agent** and a **General-purpose agent** depending on whether a PDF document has been uploaded and the question is relevant to it.

---

## Features

- **Automatic routing** — a router agent decides whether to answer from an uploaded PDF or from general knowledge
- **RAG agent** — retrieves relevant chunks from an uploaded PDF and answers based on that context
- **General agent** — handles open-ended conversation with multi-turn chat history
- **PDF upload** — upload any PDF and ask questions about it in natural language
- **Gradio UI** — clean web interface accessible in the browser
- **OpenAI API key** — enter your key directly in the UI or load it from a `.env` file

---

## Architecture

```
User Question
     │
     ▼
 Router Agent  ──── is PDF uploaded & question related? ────┐
     │                                                       │
    No                                                      Yes
     │                                                       │
     ▼                                                       ▼
General Agent                                           RAG Agent
(GPT-4o-mini)                                        (GPT-4o-mini
 + chat history)                               + FAISS vector search)
     │                                                       │
     └───────────────────┬───────────────────────────────────┘
                         ▼
                    Response to User
```

**Stack:**
- [LangGraph](https://github.com/langchain-ai/langgraph) — agent orchestration and state graph
- [LangChain](https://github.com/langchain-ai/langchain) — LLM wrappers, document loaders, text splitters
- [FAISS](https://github.com/facebookresearch/faiss) — local vector store for PDF embeddings
- [Gradio](https://gradio.app) — web UI
- [OpenAI](https://platform.openai.com) — GPT-4o-mini for all agents and embeddings

---

## Project Structure

```
Multi agent Chatbot/
├── main.py            # Entry point — launches the Gradio app
├── ui.py              # Gradio interface definition
├── workflow.py        # LangGraph state graph (router → rag/general)
├── agents.py          # Router, RAG, and General agent logic
├── pdf_processor.py   # PDF loading, chunking, and FAISS indexing
├── schemas.py         # AgentState TypedDict shared across agents
├── config.py          # Loads OPENAI_API_KEY from .env
├── requirements.txt   # Python dependencies
├── pyproject.toml     # Project metadata
└── .env               # API keys (not committed)
```

---

## Getting Started

### Prerequisites

- Python 3.12
- An [OpenAI API key](https://platform.openai.com/api-keys)

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd "Multi agent Chatbot"
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   .venv/Scripts/activate        # Windows
   # source .venv/bin/activate   # macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set your API key** (optional — you can also enter it in the UI)
   ```bash
   cp .env.example .env
   # Edit .env and add your key:
   # OPENAI_API_KEY=sk-...
   ```

### Running the App

```bash
.venv/Scripts/python.exe main.py
```

Then open your browser at **http://127.0.0.1:7860**.

---

## Usage

1. *(Optional)* Enter your OpenAI API key in the **Settings** panel
2. *(Optional)* Upload a PDF using the **Upload PDF** button and click **Process PDF**
3. Type your question in the chat box and press **Send**
   - If a PDF is loaded and the question is about it → the **RAG Agent** answers
   - Otherwise → the **General Agent** answers with full chat history context
4. The label below the chat shows which agent handled the last response

---

## Environment Variables

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | Your OpenAI API key |

---

## Notes

- **Python 3.12 is required.** The project uses a `.python-version` file for `uv` and `pyenv` compatibility. Python 3.13+ has known incompatibilities with `langchain-core`'s Pydantic V1 layer.
- FAISS runs **locally** — no external vector database is needed.
- The PDF vector store is **in-memory** and resets when the app restarts.
