from typing import List, Dict, Any
from sentence_transformers import CrossEncoder
from .vector_db import PatentVectorDB

class AdvancedRAGPipeline:
    def __init__(self, vector_db: PatentVectorDB):
        self.vector_db = vector_db
        # Using a fast CrossEncoder for local re-ranking
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def retrieve_and_rerank(self, query: str, top_k: int = 10, rerank_top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Executes hybrid retrieval followed by cross-encoder re-ranking.
        """
        # Step 1: Base vector retrieval (Simulating Hybrid search with Dense Retrieval)
        print(f"Retrieving top {top_k} candidates from Vector DB...")
        candidates = self.vector_db.search_similar(query, top_k=top_k)
        
        if not candidates:
            return []

        # Step 2: Cross-Encoder Re-ranking
        print(f"Re-ranking top {top_k} candidates using CrossEncoder...")
        
        # In a real system, we would fetch the full text for re-ranking.
        # Here we mock it using the title as a proxy for the text.
        pairs = [[query, c["title"]] for c in candidates]
        scores = self.reranker.predict(pairs)
        
        # Attach scores and sort
        for idx, candidate in enumerate(candidates):
            candidate["rerank_score"] = float(scores[idx])
            
        # Sort by rerank score descending
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        
        return candidates[:rerank_top_k]

if __name__ == "__main__":
    from .data_loader import PatentDataLoader
    
    loader = PatentDataLoader("data/synthetic_patents.json")
    db = PatentVectorDB()
    db.index_patents(loader.load_data())
    
    rag = AdvancedRAGPipeline(db)
    query = "Quantum computing applications in secure networks"
    results = rag.retrieve_and_rerank(query, top_k=5, rerank_top_k=2)
    
    print("\nFinal Re-ranked Results:")
    for r in results:
        print(f"{r['patent_id']} - {r['title']} (Score: {r['rerank_score']:.4f})")
