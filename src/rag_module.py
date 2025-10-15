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

    def _load_documents(self, data_paths: List[str]):
        all_chunks = []
        for path in data_paths:
            if os.path.exists(path):
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    chunks = content.split('\n\n')
                    all_chunks.extend(chunks)
                except Exception as e:
                    print(f"문서 로드 오류 {path}: {e}")
                    
        
        self.document_chunks = [c.strip() for c in all_chunks if c.strip()]
        if self.document_chunks:
            print(f"총 {len(self.document_chunks)}개의 문서 청크 로드 및 임베딩 완료")
            self.document_embeddings = self.embed_model.encode(self.document_chunks)
        else:
            print("경고: 로드할 문서 청크가 없습니다.")
            
            
    def generate_response(self, user_input, chat_history=[]) -> Tuple[str, List[str]]:
        """
        RAG 검색 및 Reranking을 수행한 후, Gemini 모델의 응답을 생성하고 
        답변과 사용된 컨텍스트를 함께 반환합니다.
        """
        
        if self.document_embeddings is None:
            return "RAG 문서가 로드되지 않음, 답변불가", []
        
        user_embedding = self.embed_model([user_input])
        similarities = np.dot(user_embedding, np.transpose(self.documnent_embeddings))
        
        initial_top_k = 5
        top_k_indices = np.argsort(similarities.flatten()) [initial_top_k][::-1]
        initial_chunks = [self.document_chunks[i] for i in top_k_indices]
        
        sentence_pairs = [(user_input, chunk) for chunk in initial_chunks]
        rerank_scores = self.reranker.predict(sentence_pairs)
        
        top_final_k =1
        rerank_indices = np.argsort(rerank_scores)[-top_final_k][::-1]
        
        relevant_chunks = [initial_chunks[i] for i in rerank_indices]
        combined_chunks = "\n\n".join(relevant_chunks)
        
        system_instruction = (
            "당신은 유능한 AI 챗봇입니다. 다음 참고 자료를 활용하여 질문에 답변하세요. "
            "외부 정보는 사용하지 마세요. 참고 자료에 답변이 없다면, '정보를 찾을 수 없습니다.'라고 답변하세요.\n\n"
            f"참고 자료: {combined_chunks}"
        )
        
        contents = [{"role": "user", "parts": [user_input]}]
        
        try:
            response = self.model.generate_content(
            contents = contents,
            system_instruction = system_instruction,
            )
            
            return response.text, relevant_chunks
        
        except Exception as e:
            return f"API 호출 중 오류 발생: {e}", []