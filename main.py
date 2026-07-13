
# from src.retrieval.retriever import retrieved_docs, question
# from src.prompts.main_prompt import prompt_template
# from src.llms.openai import openai_llm
# from src.llms.groq import groq_llm


# context = "\n\n".join(document.page_content for document in retrieved_docs)


# formatted_prompt = prompt_template.format(
#     context=context,
#     question=question
# )

# response = groq_llm.invoke(formatted_prompt)

# print("Answer is:", response.content)

from fastapi import FastAPI

app = FastAPI()

@app.get("/message")
def hello_api():
    return {
        "message": "Hello FastAPI to the World"
    }