from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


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

print(chunks[0])

# ----------------------------
# Step 3: Create Embeddings
# ----------------------------