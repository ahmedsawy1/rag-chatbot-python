import logging
from fastapi import APIRouter, HTTPException
from src.api.chat_schema import ChatRequest, ChatResponse
from src.chat.rag import ask_question, ServiceUnavailableError

logger = logging.getLogger(__name__)

router = APIRouter()
    
@router.post("/ask")
def ask(request: ChatRequest):
    try: 
        answer = ask_question(request.question)

        return ChatResponse(answer=answer)
    
    except ValueError as e:
       raise HTTPException(status_code=400, detail=str(e))
    
    except ServiceUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e))  
    
    except Exception:
        logger.exception("Unexpected error while answering the question")
        raise HTTPException(
            status_code=500,
            detail="Sorry, something went wrong. Please try again"
        )    