from src.retrieval.retriever import retriever
from src.prompts.main_prompt import prompt_template
from src.llms.openai import openai_llm
from src.llms.groq import groq_llm


def fetch_context(question: str) -> list:
    """Retrieve documents for a question (used by the app and by evaluation)."""
    return retriever.invoke(question)


def answer_question(question: str) -> tuple[str, list]:
    """
    Run the full RAG pipeline.
    Returns the generated answer and the retrieved documents.
    """
    retrieved_docs = fetch_context(question)
    context = "\n\n".join(document.page_content for document in retrieved_docs)

    formatted_prompt = prompt_template.format(
        context=context,
        question=question,
    )

    response = groq_llm.invoke(formatted_prompt)
    return response.content, retrieved_docs


def ask_question(question: str) -> str:
    """Return only the answer string (used by the UI and API)."""
    answer, _ = answer_question(question)
    return answer
