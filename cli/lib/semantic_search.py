import numpy as np
import os
from .search_utils import load_movies


class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.embeddings = None
        self.documents = None
        self.document_map = dict()

        self.model = SentenceTransformer(model_name)

    def generate_embedding(self, text):
        if not text or text.isspace():
            raise ValueError
        return self.model.encode([text])[0]

    def build_embeddings(self, documents):
        self.documents = documents
        doc_list = list()
        for document in documents:
            self.document_map[document["id"]] = document
            doc_list.append(f"{document['title']}: {document['description']}")
        self.embeddings = self.model.encode(show_progress_bar=True, sentences=doc_list)
        with open("cache/movie_embeddings.npy", "wb") as f:
            np.save(f, self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents):
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}
        if os.path.exists("cache/movie_embeddings.npy"):
            with open("cache/movie_embeddings.npy", "rb") as f:
                self.embeddings = np.load(f)
        if self.embeddings is not None and len(self.embeddings) == len(self.documents):
            return self.embeddings
        return self.build_embeddings(documents)

    def search(self, query, limit):
        if self.embeddings is None or self.documents is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
        embedding = self.generate_embedding(query)
        #similarity_score = [cosine_similarity(embedding, doc_embedding) for doc_embedding in self.embeddings]
        doc_sim = []
        for i, doc in enumerate(self.documents):
            doc_sim.append((cosine_similarity(embedding, self.embeddings[i]), doc))
        doc_sim.sort(key=lambda x: x[0], reverse=True)
        return [{ "similarity_score": doc[0], "title": doc[1]["title"], "description": doc[1]["description"] } for doc in doc_sim[:limit]]


def verify_model():
    semanticsearch = SemanticSearch()
    print(f"Model loaded: {semanticsearch.model}")
    print(f"Max sequence length: {semanticsearch.model.max_seq_length}")


def embed_text(text):
    sematicsearch = SemanticSearch()
    embedding = sematicsearch.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")


def verify_embeddings():
    sematicsearch = SemanticSearch()
    movies = load_movies("data/movies.json")
    sematicsearch.load_or_create_embeddings(movies)
    print(f"Number of docs:   {len(sematicsearch.documents)}")
    print(f"Embeddings shape: {sematicsearch.embeddings.shape[0]} vectors in {sematicsearch.embeddings.shape[1]} dimensions")


def embed_query_text(query):
    sematicsearch = SemanticSearch()
    embedding = sematicsearch.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


def semantic_search(query, limit):
    semanticsearch = SemanticSearch()
    movies = load_movies("data/movies.json")
    semanticsearch.load_or_create_embeddings(movies)
    results = semanticsearch.search(query, limit)
    i = 1
    for result in results:
        print(f"{i}. {result['title']} (Score: {result['similarity_score']:.4f})\n {result['description']}\n")
        i += 1

