"""
Hybrid retrieval pipeline:

    Query
      ├─ Dense (Chroma) - Semantic Search ( Meaning ) → top DENSE_K
      └─ BM25 (keywords) - Keyword Search → top BM25_K
              ↓
         RRF fusion  (rank-based; score scales differ)
              ↓
         Cross-encoder rerank  (query + doc scored together)
              ↓
         top RERANK_TOP_K  → LLM context
"""

import re
from functools import lru_cache
from typing import Any
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from src.ingestion.vectore_store import vector_store
from src.core.config import config
from src.ingestion.splitter import chunks

Filter = dict[str, Any] | None

def _bm25_preprocess(text: str) -> list[str]:
    # "Minimum WARRANTY Period" -> ["minimum", "warranty", "period"]
    return re.findall(r"[a-z0-9]+", text.lower())

bm25_retriever = BM25Retriever.from_documents(
    chunks,
    preprocess_func=_bm25_preprocess
)

bm25_retriever.k = config.BM25_K

@lru_cache(maxsize=1)
def _get_ranker():
    from flashrank import Ranker
    
    return Ranker(model_name=config.RERANK_MODEL, cache_dir=config.RERANK_CACHE_DIR)

def _dense_search(query: str, metadata_filter: Filter = None) -> list[Document]:
    kwargs: dict[str, Any] = {"k" : config.DENSE_K } 
    
    if metadata_filter:
        kwargs["filter"] = metadata_filter
        
    return vector_store.similarity_search(query, **kwargs)      

def _bm25_search(query: str, metadata_filter: Filter = None) -> list[Document]:
    
    if not metadata_filter:
        return bm25_retriever.invoke(query)
    
    matching = [
        chunk
        for chunk in chunks
        if all(
            chunk.metadata.get(key) == value for key, value in metadata_filter.items()
        )
    ]
    
    if not matching:
        return []
    
    scoped = BM25Retriever.from_documents(
        matching, preprocess_func=_bm25_preprocess
    )
    
    scoped.k = min(config.BM25_K, len(matching))
    
    return scoped.invoke(query)

retriever = vector_store.as_retriever(search_type=config.SEARCH_TYPE, search_kwargs={"k": config.RETRIEVER_K})

