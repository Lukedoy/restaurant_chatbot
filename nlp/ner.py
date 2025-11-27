import re
import json
from nlp.embeddings import EmbeddingModel

class NER:
    def __init__(self, menu_path="data/menu.json"):
        with open(menu_path) as f:
            self.menu = json.load(f)
        self.item_names = [item["name"] for item in self.menu]
        self.emb_model = EmbeddingModel()
        self.item_embeddings = self.emb_model.encode(self.item_names)

    def get_quantity(self, text):
        m = re.search(r"\b(\d+)\b", text)
        return int(m.group()) if m else 1

    def get_item(self, text):
        text_emb = self.emb_model.encode(text)
        idx = self.emb_model.most_similar(text_emb, self.item_embeddings)
        return self.item_names[idx]
