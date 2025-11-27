import json
from nlp.embeddings import EmbeddingModel

class Recommender:
    def __init__(self, menu_path="data/menu.json"):
        with open(menu_path) as f:
            self.menu = json.load(f)
        self.emb_model = EmbeddingModel()
        self.item_names = [item["name"] for item in self.menu]
        self.embeddings = self.emb_model.encode(self.item_names)

    def recommend(self, query="spicy"):
        query_emb = self.emb_model.encode(query)
        idx = self.emb_model.most_similar(query_emb, self.embeddings)
        return self.item_names[idx]
