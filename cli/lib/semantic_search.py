class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)


def verify_model():
    sematicsearch = SemanticSearch()
    print(f"Model loaded: {sematicsearch.model}")
    print(f"Max sequence length: {sematicsearch.model.max_seq_length}")