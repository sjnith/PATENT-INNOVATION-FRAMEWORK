from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any

class PatentVectorDB:
    def __init__(self, collection_name: str = "patents"):
        # Initialize an in-memory Qdrant client for rapid prototyping
        self.client = QdrantClient(":memory:")
        self.collection_name = collection_name
        # BGE-M3 is ideal, but using a smaller model for local testing speed
        self.encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")
        
        self._create_collection()

    def _create_collection(self):
        """Creates the Qdrant collection with the appropriate vector size."""
        vector_size = self.encoder.get_sentence_embedding_dimension()
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size, 
                    distance=models.Distance.COSINE
                )
            )
        print(f"Collection '{self.collection_name}' created with vector size {vector_size}.")

    def index_patents(self, patents: List[Dict[str, Any]]):
        """Encodes and indexes patents into Qdrant."""
        points = []
        for i, patent in enumerate(patents):
            # Combine abstract and claims for rich semantic representation
            text_to_encode = patent["abstract"] + " " + " ".join(patent["claims"])
            embedding = self.encoder.encode(text_to_encode).tolist()
            
            point = models.PointStruct(
                id=i,
                vector=embedding,
                payload={
                    "patent_id": patent["patent_id"],
                    "title": patent["title"],
                    "technology": patent["technology"]
                }
            )
            points.append(point)
            
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        print(f"Indexed {len(points)} patents into Qdrant.")

    def search_similar(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Searches for similar patents based on semantic meaning."""
        query_vector = self.encoder.encode(query).tolist()
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k
        ).points
        
        results = []
        for hit in search_result:
            results.append({
                "patent_id": hit.payload["patent_id"],
                "title": hit.payload["title"],
                "similarity_score": hit.score
            })
        return results

if __name__ == "__main__":
    from data_loader import PatentDataLoader
    
    loader = PatentDataLoader("data/synthetic_patents.json")
    patents = loader.load_data()
    
    db = PatentVectorDB()
    db.index_patents(patents)
    
    # Test semantic search
    query = "New methods for secure cryptography using quantum mechanics"
    print(f"\nSearching for: '{query}'")
    results = db.search_similar(query)
    for res in results:
        print(f"Match: {res['patent_id']} - {res['title']} (Score: {res['similarity_score']:.4f})")
