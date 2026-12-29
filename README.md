# LangChain Conversational Assistant

A FastAPI assistant using an OpenAI chat model, a bounded session memory buffer, an in-memory vector store with OpenAI embeddings, and optional Tavily web search. The fictional knowledge base is in `data/`.

## Architecture
POST /chat → session history → LangChain chat model → tool calls (local vector retrieval / optional web search) → answer → session buffer.

## Run locally (Windows PowerShell)
Install Python 3.11. Open this folder in VS Code.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```
Edit `.env` and set `OPENAI_API_KEY`. Optionally set `TAVILY_API_KEY` for web search. API usage may incur charges. Never commit `.env` or share keys.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs and try POST /chat:

```json
{"session_id":"student-1","message":"How much does the Python course cost?"}
```
Then send a follow-up with the same session ID: `How long does it last?` The response includes `answer` and `tools_used`. The local knowledge base is embedded on first retrieval; OpenAI credentials and internet access are required. Ask a current-events question to exercise web search when Tavily is configured. DELETE `/sessions/student-1` clears the session. GET `/health` checks the API process only.

## Docker
Start Docker Desktop, create `.env` as above, then:

```powershell
docker compose up --build -d
```
Visit http://localhost:8000/docs. Stop with `docker compose down`.

## Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
Tests mock the LLM and do not require an API key. Live retrieval and model calls require credentials and are not covered by offline tests.

## Deployment
Deploy the Docker image to a hosting service that supports containers; set API keys as environment secrets, expose port 8000, and verify `/health`, `/docs` and `/chat`. The included Compose file is for local development. Do not expose this unauthenticated demo publicly without authentication, rate limits, and appropriate data protections. Session memory and vector index are process-local and reset on restart; use a shared persistent store for production. Do not use sensitive documents in this demo.

## Evidence and submission
Capture actual successful chat responses showing retrieval and a follow-up, plus web search if configured. Add screenshots to `evidence/`, with secrets redacted. Push this folder to a public GitHub repository (suggested: `langchain-retrieval-tool-assistant`) and submit its URL. Live API calls and deployment must be verified with your own credentials; no live results are claimed here.
