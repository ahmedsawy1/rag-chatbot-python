from langchain_openai import OpenAIEmbeddings, ChatOpenAI
import os
from dotenv import load_dotenv

load_dotenv()


openai_llm = ChatOpenAI(
    model="gpt-5.5",
    api_key=os.getenv("OPENAI_API_KEY")
)
