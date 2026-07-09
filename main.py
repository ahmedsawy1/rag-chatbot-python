from langchain_community.document_loaders import TextLoader, DirectoryLoader

loader = DirectoryLoader(
    "data/",
    glob="**/*.txt",
    loader_cls=TextLoader,
)

documents = loader.load()

print(documents)
