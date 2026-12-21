# 🔬 ResearchScribe — Multi-Agent Research System

ResearchScribe is a Streamlit research assistant that coordinates specialized AI agents to search the web, read a relevant source, write a structured report, and critique the result. It also curates related images and offers follow-up Q&A over the report.

Built with Python, LangChain, Tavily, and Streamlit, with model failover across Groq, OpenRouter, and Cohere.

## 📌 Overview

Enter a research topic and ResearchScribe runs these stages:

| # | Agent / stage | Purpose | Tool | Preferred model | Fallback |
|---|---|---|---|---|---|
| 01 | Search Agent | Finds current, relevant web sources | Tavily search | GPT-OSS-20B (Groq) | Qwen3.8-27B (Groq) |
| 02 | Reader Agent | Scrapes the most relevant page for details | Requests and BeautifulSoup | GPT-OSS-120B (Groq) | GPT-OSS-20B (Groq) |
| 03 | Writer | Produces a structured research report | LangChain prompt chain | GPT-OSS-120B (OpenRouter) | GPT-OSS-20B (OpenRouter) |
| 04 | Critic | Scores the report and lists strengths and improvements | LangChain prompt chain | Command A Plus (Cohere) | None configured |
| 05 | Image curation | Finds and verifies images related to the report | Tavily and image checks | — | Best effort; report remains available if image retrieval fails |

The search, reader, writer, and critic models can be changed through role chains in `llm_failsafe.py` or environment overrides.

## ✨ Features

- Streamlit interface with per-stage progress and elapsed times
- Login and account creation with per-user research history
- Persistent history in Turso when configured, or local SQLite for development
- Automatic model failover after provider errors such as rate limits or timeouts
- Suggested research topics when opening the app
- Related image curation with source links
- PDF report download
- Multimodal report indexing for follow-up Q&A over report text, tables, and visuals
- Web search for follow-up questions when the report does not contain the answer
- Command-line research pipeline and model-provider status check

## 🏗️ Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit app.py]
    UI -->|sign in / load history| AUTH[auth.py]
    AUTH --> DB[(Turso or local SQLite)]
    UI -->|research topic| SEARCH[Search agent]

    subgraph RESEARCH[Research pipeline]
        SEARCH -->|web_search| TAVILY[Tavily Search]
        TAVILY -->|results and URLs| READ[Reader agent]
        READ -->|scrape_url| SCRAPE[Requests + BeautifulSoup]
        SCRAPE -->|page content| WRITE[Writer chain]
        SEARCH -->|search results| WRITE
        WRITE -->|draft report| CRITIC[Critic chain]
    end

    SEARCH -. role model chain .-> FAILSAFE[llm_failsafe.py]
    READ -. role model chain .-> FAILSAFE
    WRITE -. role model chain .-> FAILSAFE
    CRITIC -. role model chain .-> FAILSAFE
    FAILSAFE --> PROVIDERS[Groq / OpenRouter / Cohere]

    CRITIC --> RESULT[Report + critic review]
    RESULT --> IMAGES[Image curation via res_with_img.py]
    IMAGES --> PDF[Report with related images / PDF export]
    PDF --> UI
    UI -->|save and reload runs| AUTH

    UI -->|optional report Q&A| RAG[rag_assistant.py]
    PDF -->|index report text, tables, visuals| RAG
    RAG -->|visual descriptions| VISION[Cohere vision model]
    RAG -->|embeddings| EMBED[Cohere embeddings]
    RAG -->|answer / web fallback| QA[NVIDIA model + Tavily]
    QA --> UI
```

`llm_failsafe.py` tries each role's preferred model first and moves through its configured fallback chain when a provider call fails. The report Q&A path is optional and runs after a report is available; it indexes the report for follow-up questions and can search the web when the report does not contain an answer.

## 📁 Project Structure

```text
.
├── app.py            # Streamlit interface and research workflow
├── agents.py         # Search and reader agents, writer and critic chains
├── auth.py           # Login, accounts, and research-history storage
├── llm_failsafe.py   # Model providers, role chains, and failover
├── pipeline.py       # Command-line pipeline entry point
├── rag_assistant.py  # Report indexing and follow-up Q&A
├── res_with_img.py   # Image curation and Markdown/PDF report helpers
├── tools.py          # Tavily web search and page scraping tools
├── ICON.png          # Application icon
├── requirements.txt  # Python dependencies
└── README.md
```

Runtime data such as `users.db`, `history/`, and `research_history.json` may be created by the app. Keep user data and API credentials out of source control.

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or newer
- A Tavily API key for web search
- At least one configured LLM provider key for the research pipeline
- For report Q&A: Cohere, NVIDIA, and Tavily API keys

### Installation

```bash
git clone https://github.com/SDEYHAX91/ResearchScribe---Multi-Agentic-Research-System.git
cd ResearchScribe---Multi-Agentic-Research-System

python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root and add the keys for the providers and features you plan to use:

```env
# Search and page research
TAVILY_API_KEY=

# Research agents: add one or more provider keys
GROQ_API_KEY=
OPENROUTER_API_KEY=
COHERE_API_KEY=

# Optional: remote account and research-history storage
TURSO_DATABASE_URL=
TURSO_AUTH_TOKEN=

# Optional: local SQLite database path
AUTH_DB_PATH=users.db

# Report Q&A uses NVIDIA and Cohere in addition to Tavily
NVIDIA_API_KEY=
```

Never commit `.env`, API keys, local database files, or private research history. On Render, set secrets in the service's Environment settings. For hosted persistent accounts and history, configure both `TURSO_DATABASE_URL` and `TURSO_AUTH_TOKEN`; otherwise local SQLite is used and may be ephemeral on the hosting provider.

### Run the Streamlit app

```bash
streamlit run app.py
```

Create an account in the app, sign in, and enter a topic to start research.

### Run from the command line

```bash
python pipeline.py
```

### Check configured model providers

```bash
python llm_failsafe.py
```


## ☁️ Deploying on Render

Create a **Web Service** connected to this repository and use the repository root as the Root Directory (leave the field blank for the root). Use:

```text
Build Command: pip install -r requirements.txt
Start Command: streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
```

Add the required API keys and any Turso settings under the service's Environment settings. Do not commit `.env`.
## ⚙️ Customizing Models

The default role chains are in `ROLE_CHAINS` in `llm_failsafe.py`. A role can also be overridden with a comma-separated environment variable; the first model is preferred and later models are fallbacks.

For example:

```env
LLM_CHAIN_SEARCH=groq:openai/gpt-oss-20b,groq:qwen/qwen3.8-27b
LLM_CHAIN_WRITER=openrouter:openai/gpt-oss-120b,openrouter:openai/gpt-oss-20b
```

Supported role overrides are `LLM_CHAIN_SEARCH`, `LLM_CHAIN_READER`, `LLM_CHAIN_WRITER`, and `LLM_CHAIN_CRITIC`.

## 🛠️ Tech Stack

Python · Streamlit · LangChain · Tavily · Requests · BeautifulSoup · Groq · OpenRouter · Cohere · NVIDIA AI Endpoints · Turso / SQLite

## 🗺️ Roadmap

- [ ] Let the Reader agent scrape multiple sources
- [ ] Add a revision loop so the Writer can improve a report using Critic feedback
- [ ] Support DOCX export
- [ ] Add configured fallback models for the Critic role

## 🤝 Contributing

Contributions are welcome. Fork the repository, create a feature branch, and open a pull request.

