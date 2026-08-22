import logging
import gradio as gr
from src.chat.rag import ask_question, ServiceUnavailableError

logger = logging.getLogger(__name__)

def respond(message: str, history: list) -> str:
    try:
        return ask_question(message)
    except (ValueError, ServiceUnavailableError) as e:
        return str(e)
    except Exception:
        logger.exception("Unexpected error in Gradio chat")
        return "Sorry, something went wrong. Please try again"
        

demo = gr.ChatInterface(
    fn=respond,
    title="RAG Chatbot CCC / 3C",
    description="Ask a question about CCC",
    examples=[
        "What is the best car?",
        "What is 3C?",
        "What is your privacy policy?"
    ]
)