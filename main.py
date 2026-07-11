from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

import os
from dotenv import load_dotenv

load_dotenv()

# ----------------------------
# Step 1: Load the Documents
# ----------------------------

loader = DirectoryLoader(
    "data/",
    glob="**/*.txt",
    loader_cls=TextLoader,
)

documents = loader.load()

# ----------------------------
# Step 2: Split Documents into Chunks
# ----------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)


# ----------------------------
# Step 3: Create Embeddings
# ----------------------------

# embeddings = GoogleGenerativeAIEmbeddings(
#     model="gemini-embedding-2",
#     google_api_key=os.getenv("GOOGLE_API_KEY")
# )

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.getenv("OPENAI_API_KEY")
)


# ----------------------------
# Step 4: Store Embeddings in Chroma
# ----------------------------
vector_store = Chroma.from_documents(
    documents=chunks, 
    embedding=embeddings,
    persist_directory="data/chroma_db"
)


# ---------------------------------------------
# Second Pipeline:
# Retrieval-Augmented Generation
# ---------------------------------------------

# ----------------------------
# Step 1: Define the Question
# ----------------------------
question = input("Enter your question")

# ----------------------------
# Step 2,3: Create an Embedding for question and Retrieve Relevant Chunks
# ----------------------------

retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
retrieved_docs = retriever.invoke(question)

# ----------------------------
# Step 4: Create the Prompt
# ----------------------------
context = "\n\n".join(document.page_content for document in retrieved_docs)

prompt_template = ChatPromptTemplate.from_template(
    """
    You are an AI assistant.
    If you don't know the answer in the context, say "I don't know".
    Context: {context} Question: {question}
    Answer:
    """
)

formatted_prompt = prompt_template.format(
    context=context,
    question=question
)

# ----------------------------
# Step 5: Generate the Answer
# ----------------------------
# llm = ChatGroq(
#     model="qwen/qwen3-32b",
#     api_key=os.getenv("GROQ_API_KEY")
# )

llm = ChatOpenAI(
    model="gpt-5.5",
    api_key=os.getenv("OPENAI_API_KEY")
)

response = llm.invoke(formatted_prompt)

print("Answer is:", response.content)