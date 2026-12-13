# MarketInsight

### AI-powered Indian equity research, market-news intelligence, and FinBERT sentiment analysis

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white) ![React](https://img.shields.io/badge/Frontend-React-61DAFB?logo=react&logoColor=black) ![TypeScript](https://img.shields.io/badge/Language-TypeScript-3178C6?logo=typescript&logoColor=white) ![LangGraph](https://img.shields.io/badge/Agent-LangGraph-1C3C3C) ![FinBERT](https://img.shields.io/badge/NLP-FinBERT-6A5ACD)

MarketInsight is a conversational stock-market research assistant that brings company data, Indian market news, sector coverage, and financial-news sentiment into one interface. Users can ask natural-language questions, retrieve company and NIFTY 50 news, and explore article-, sector-, and event-level sentiment through an interactive dashboard.

> **Project status:** Local development build. The frontend build, backend health endpoint, basic chat flow, and NIFTY 50 dashboard have been tested locally. No public production URL is claimed here.

---

## ðŸ“¸ Project Screenshots

### MarketInsight AI Chatbot

![MarketInsight Chatbot](docs/images/marketinsight-chat-experience.png)


### NIFTY 50 news and sector dashboard

The dashboard combines recent market headlines, a data-freshness notice, sector filters, and sentiment-oriented views. In this captured view, the Pharmaceuticals filter is selected, so the article count reflects that filtered sector.


### Conversational research experience

Users can ask finance questions in natural language and receive structured explanations in the chat interface.


---

## Key capabilities

- **Conversational market research:** Ask natural-language questions about stocks, company fundamentals, market concepts, and news.
- **Company market data:** Retrieve stock quotes and recent historical OHLCV data through `yfinance` / Yahoo Finance.
- **Company-specific news:** Query NewsData.io first, with Yahoo Finance Search used as a fallback when no relevant primary-source articles are returned.
- **NIFTY 50 news aggregation:** Search a project-maintained list of 50 constituents in grouped requests and associate relevant headlines with companies and sectors.
- **News relevance checks:** Apply company/ticker matching and disambiguation to reduce unrelated headline attribution.
- **FinBERT sentiment analysis:** Classify financial headlines as Positive, Neutral, or Negative and retain the model's probability scores for each class.
- **Sector-level analysis:** Summarize article coverage and sentiment by project-defined sector.
- **Event-level analysis:** Group related headlines heuristically and summarize their sentiment probabilities.
- **Interactive sector filters:** Filter the already-returned dashboard data locally, without making another news API request for each filter selection.
- **Source transparency:** Display publishers, article links, publication timestamps, and a news-freshness notice where available.

## Engineering highlights

- **Tool-using AI agent:** LangGraph routes user requests to focused financial and news tools instead of relying only on free-form model generation.
- **Multiple data integrations:** Company news uses a primary provider with a fallback path; market prices and historical data use Yahoo Finance access through `yfinance`.
- **Financial NLP pipeline:** FinBERT inference produces three-class scores that are retained at article level and reused for sector / event summaries.
- **Data-quality safeguards:** Headline-to-company relevance checks help reduce ticker/name ambiguity and unrelated matches.
- **Quota-aware retrieval:** NIFTY 50 news is grouped into requests and cached in-process to reduce repeated provider calls.
- **Responsive frontend behavior:** Sector filtering is client-side, so changing a filter does not require another news retrieval request.

## Technology stack

| Area | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Conversational UI | OpenUI React UI and custom `MarketNewsDashboard` component |
| Backend API | FastAPI, Uvicorn |
| Agent orchestration | LangGraph, LangChain tools / ToolNode |
| LLM connectivity | LangChain OpenAI-compatible client with the configured Thesys endpoint |
| Market data | `yfinance` / Yahoo Finance |
| News data | NewsData.io; Yahoo Finance Search fallback for company news |
| Financial NLP | ProsusAI/FinBERT, PyTorch, Transformers |
| Configuration | `python-dotenv` |

## How it works

```mermaid
flowchart TD
    U[User] --> FE[React + OpenUI frontend]
    FE -->|POST /api/chat| API[FastAPI]
    API --> AG[LangGraph agent]
    AG --> LLM[Configured LLM endpoint]
    AG --> TOOLS[LangChain tools]
    TOOLS --> YF[yfinance / Yahoo Finance]
    TOOLS --> ND[NewsData.io]
    TOOLS --> FB[FinBERT sentiment pipeline]
    YF --> R[Structured market and news results]
    ND --> R
    FB --> R
    R --> AG
    AG -->|Streaming response| FE
    FE --> UI[OpenUI response and dashboards]
    UI --> FILTER[Client-side sector filtering]
```

### NIFTY 50 news flow

1. The agent calls the market-news tool for a market-wide or NIFTY 50 news request.
2. The backend searches the configured constituent list in groups, normalizes article metadata, and matches headlines to companies.
3. Matched companies are mapped to project-defined sectors.
4. FinBERT analyses the retrieved headlines and returns Positive, Neutral, and Negative probability scores.
5. The backend prepares article-level, sector-level, and heuristic event-level summaries.
6. The frontend renders the dashboard. Sector selection filters the returned dataset locally.

## Data sources and API routes

| Source / route | Purpose |
|---|---|
| `yfinance` / Yahoo Finance | Stock quote, historical market data, company details, and company-news fallback |
| NewsData.io | Company and NIFTY 50 news retrieval |
| ProsusAI/FinBERT | Financial headline sentiment classification |
| `GET /health` | Backend health check |
| `POST /api/chat` | Chat request / streaming response endpoint |

## Local setup

The commands below reflect the project's Windows PowerShell workflow. Run the backend and frontend in **two separate PowerShell windows**.

### 1. Backend environment

From the repository root:

```powershell
cd B:\Projects\MarketInsight

py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Install the CPU build of PyTorch and Transformers if they are not already included in the dependency file:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers
```

Use a Python version supported by the project's pinned dependencies and the selected PyTorch wheel. On first use, FinBERT model weights may need to be downloaded and cached locally.

### 2. Configure environment variables

Create a `.env` file in the repository root. Add your own keys; **never commit this file**.

```env
THESYS_API_KEY=your_thesys_api_key
THESYS_API_BASE_URL=https://api.thesys.dev/v1
NEWSDATA_API_KEY=your_newsdata_api_key

# Optional tracing configuration
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://cloud.langfuse.com
```

`THESYS_API_KEY` and `NEWSDATA_API_KEY` are backend secrets. Do not expose them through frontend `VITE_*` variables. Langfuse is optional; without its credentials, tracing is disabled.

### 3. Start the backend

In the first PowerShell window, from the repository root:

```powershell
cd B:\Projects\MarketInsight
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

Verify the health endpoint:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

### 4. Start the frontend

In a second PowerShell window:

```powershell
cd B:\Projects\MarketInsight\frontend
npm.cmd install
npx.cmd openui generate src/library.ts --spec --out src/generated/spec.json
npm.cmd run dev
```

Open **http://localhost:3000**. The local Vite proxy forwards `/api` requests to the FastAPI backend at `http://localhost:8000`.

> In PowerShell, `npm.cmd` / `npx.cmd` can be used when script execution policy blocks the `.ps1` shims.

## Tests and verification

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m py_compile .\main.py .\MarketInsight\components\agent.py .\MarketInsight\utils\tools.py .\MarketInsight\utils\sentiment.py .\MarketInsight\utils\news_relevance.py

.\.venv\Scripts\python.exe -m unittest discover -s .\MarketInsight\tests -v

.\.venv\Scripts\python.exe -m pip check

Push-Location .\frontend
npm.cmd run build
Pop-Location
```

### Local verification recorded during development

- Python syntax compilation completed successfully for the backend files.
- The automated unit / contract suite completed with **9 tests passing**.
- The frontend production build completed successfully with Vite. Dependency annotation and bundle-size messages were warnings, not build errors.
- `GET /health` returned HTTP `200 OK`.
- A natural-language P/E ratio chat request returned a rendered answer.
- The NIFTY 50 FinBERT dashboard rendered in the frontend, including the freshness notice and sector filters.

These are local development checks, not a claim of a completed public deployment or a production load test.

## Important methodology notes and limitations

- **News freshness:** The configured NewsData.io free-plan notice states that news may be delayed by up to 12 hours and is limited to the past 48 hours. Treat results as recent coverage, not guaranteed real-time coverage.
- **Coverage:** News returned by a provider is not exhaustive. A company with no returned headline should not be interpreted as having no news.
- **FinBERT scores:** The Positive / Neutral / Negative values are model softmax estimates. They are not calibrated prediction accuracy, a stock-price forecast, or a probability of investment returns.
- **Sector and event aggregation:** Sector and event summaries use unweighted averages of available article probability vectors. Repeated coverage of the same event can influence the aggregate.
- **Event grouping:** Event clusters are heuristic headline / company-similarity groups, not independently verified real-world events.
- **Market data availability:** `yfinance` is a third-party data access library; data availability and field completeness can vary.
- **Conversation state:** The current LangGraph `MemorySaver` checkpoint is in-memory. Do not assume conversation history survives a backend restart unless persistent storage is configured.
- **Financial use:** MarketInsight is a research and educational tool, not investment advice. Users should independently verify information before making financial decisions.
- **Model licence:** The ProsusAI/FinBERT model weights are listed under CC BY-NC-SA 4.0. Review the model licence and use conditions before any commercial deployment.

## Repository structure

```text
MarketInsight/
â”œâ”€â”€ main.py
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ .env.example                 # Template only; create a private .env locally
â”œâ”€â”€ MarketInsight/
â”‚   â”œâ”€â”€ components/
â”‚   â”‚   â””â”€â”€ agent.py             # LangGraph agent and system instructions
â”‚   â”œâ”€â”€ tests/
â”‚   â”‚   â”œâ”€â”€ test_market_news_contract.py
â”‚   â”‚   â””â”€â”€ test_news_relevance.py
â”‚   â””â”€â”€ utils/
â”‚       â”œâ”€â”€ tools.py             # Market, company, and news tools
â”‚       â”œâ”€â”€ sentiment.py         # FinBERT inference and aggregation helpers
â”‚       â””â”€â”€ news_relevance.py    # Company/news relevance checks
â”œâ”€â”€ frontend/
â”‚   â”œâ”€â”€ public/                  # Static assets
â”‚   â””â”€â”€ src/
â”‚       â”œâ”€â”€ App.tsx
â”‚       â”œâ”€â”€ library.ts
â”‚       â””â”€â”€ components/
â”‚           â”œâ”€â”€ MarketNewsDashboard.tsx
â”‚           â””â”€â”€ MarketNewsDashboard.css
â””â”€â”€ README.md
```

## Deployment considerations

The project has been verified locally; a public production deployment has not been completed in this release. A typical deployment separates the Vite frontend from the FastAPI backend. For a hosted frontend, configure `VITE_API_BASE_URL` with the public backend origin and allow the exact frontend origin in the backend CORS settings. Keep provider credentials only in the backend environment.

FinBERT runs through PyTorch and Transformers, so backend memory requirements are materially higher than a lightweight API-only service. Size and test the hosting plan against model loading and inference before launch. Review the FinBERT model licence before commercial use.

## Future improvements

- Add persistent conversation storage and user/session management.
- Add monitoring for provider availability, API quota usage, latency, and model inference time.
- Improve event deduplication and evaluate sentiment outputs against a labelled financial-news dataset.
- Add CI checks and a hosted deployment after licence, memory, and environment requirements are reviewed.

---

**Built as an end-to-end AI + full-stack financial technology project**, combining backend orchestration, external data integrations, financial NLP, and an interactive React experience.
