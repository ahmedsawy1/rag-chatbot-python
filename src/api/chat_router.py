from fastapi import APIRouter
from src.api.chat_schema import ChatRequest, ChatResponse

from src.retrieval.retriever import retriever
from src.prompts.main_prompt import prompt_template
from src.llms.openai import openai_llm
from src.llms.groq import groq_llm





router = APIRouter()
    
@router.post("/ask")
def ask_question(request: ChatRequest):
    
    retrieved_docs = retriever.invoke(request.question)
    context = "\n\n".join(document.page_content for document in retrieved_docs)


    formatted_prompt = prompt_template.format(
        context=context,
        question=request.question
    )

    response = openai_llm.invoke(formatted_prompt)

    return ChatResponse(answer=response.content)
        