from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.assistant import answer, memory

app = FastAPI(title='LangChain Retrieval & Tool Assistant', version='1.0.0')

class ChatRequest(BaseModel):
    session_id: str = Field(default='demo', min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)

class ChatResponse(BaseModel):
    session_id: str
    answer: str
    tools_used: list[str]

@app.get('/health')
def health():
    return {'status': 'ok'}

@app.post('/chat', response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=422, detail='Message cannot be blank')
    try:
        result = answer(req.message, req.session_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail='Assistant service unavailable; check API key and provider status.') from exc
    return {'session_id': req.session_id, **result}

@app.delete('/sessions/{session_id}')
def clear_session(session_id: str):
    memory.clear(session_id)
    return {'status': 'cleared', 'session_id': session_id}
