import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage

from .rag_chain import get_rag_chain

app = FastAPI(title="Esther Kudoro RAG Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_chain = get_rag_chain()

class Message(BaseModel):
    role: str
    content: str

class QueryRequest(BaseModel):
    question: str
    chat_history: Optional[List[Message]] = []

class QueryResponse(BaseModel):
    answer: str
    question: str

sessions = {}

class SessionRequest(BaseModel):
    question: str
    session_id: str

@app.get("/")
def read_root():
    return {"message": "Esther Kudoro RAG Assistant API", "status": "running"}

@app.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    try:
        chat_history = []
        for msg in request.chat_history:
            if msg.role == "user":
                chat_history.append(HumanMessage(content=msg.content))
            elif msg.role == "assistant":
                chat_history.append(AIMessage(content=msg.content))

        answer = rag_chain.invoke({
            "question": request.question,
            "chat_history": chat_history,
        })

        return QueryResponse(answer=answer, question=request.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/{session_id}", response_model=QueryResponse)
def chat_with_session(session_id: str, request: QueryRequest):
    try:
        if session_id not in sessions:
            sessions[session_id] = []

        chat_history = sessions[session_id]
        answer = rag_chain.invoke({
            "question": request.question,
            "chat_history": chat_history,
        })

        sessions[session_id].extend([
            HumanMessage(content=request.question),
            AIMessage(content=answer),
        ])

        return QueryResponse(answer=answer, question=request.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/chat/{session_id}")
def clear_session(session_id: str):
    if session_id in sessions:
        del sessions[session_id]
        return {"message": f"Session {session_id} cleared"}
    return {"message": f"Session {session_id} not found"}

@app.get("/health")
def health_check():
    return {"status": "healthy", "vectorstore": "loaded"}
