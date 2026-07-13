from fastapi import APIRouter
from src.api.chat_schema import ChatRequest, ChatResponse

router = APIRouter()
    
@router.post("/ask")
def ask_question(request: ChatRequest):
    return {
        "question": request.question,
        "answer": "This is a temp answer"
    }
        