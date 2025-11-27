from sentence_transformers import SentenceTransformer, util
import torch

class EmbeddingModel:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return self.model.encode(texts, convert_to_tensor=True)

    def most_similar(self, query_emb, embeddings_list):
        scores = util.cos_sim(query_emb, embeddings_list)[0]
        return torch.argmax(scores).item()
