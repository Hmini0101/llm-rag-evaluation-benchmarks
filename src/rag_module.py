import os
import numpy as np
from google.genai import GenerativeModel
from sentence_transformers import SentenceTransformer, CrossEncoder
from typing import List, Tuple


class RAGChatbot:
    def __init__(self, api_key_var: str, model_name: str, data_paths: List(str)):
        self.model = GenerativeModel(
            model_name = model_name,
            api_key = os.environ.get(api_key_var)
        )
        
        # RAG 검색 모델 및 Reranker 초기화
        self.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.reranker = CrossEncoder('cross-encoder/ms-macro-MiniLM-L-6-v2')
        
        # 문서 로드 및 임베딩 계산
        self.document_chunks: List[str] = []
        self.document_embeddings = None
        self._land_documents(data_paths)

