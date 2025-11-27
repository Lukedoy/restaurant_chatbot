import pickle
import json
from nlp.ner import NER
from nlp.recommender import Recommender

class ChatBot:
    def __init__(self, model_name="lr"):  # choose default model
        self.model = pickle.load(open(f"models/{model_name}_model.pkl", "rb"))
        self.vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))
        self.ner = NER()
        self.recommender = Recommender()
        with open("data/menu.json") as f:
            self.menu = json.load(f)

    def handle(self, text, state):
        X_vec = self.vectorizer.transform([text])
        intent = self.model.predict(X_vec)[0]
        state.last_intent = intent

        # Greeting
        if intent == "greeting":
            return "Hello! How can I help you today?"

        # Menu
        if intent == "ask_menu":
            menu_text = "\n".join([f"{i['name']} - ${i['price']}" for i in self.menu])
            return f"Our menu:\n{menu_text}"

        # Order
        if intent == "order_item":
            item = self.ner.get_item(text)
            qty = self.ner.get_quantity(text)
            state.add_item(item, qty)
            return f"Added {qty} × {item} to your order."

        # Recommendation
        if intent == "ask_recommendation":
            keywords = text.lower()
            recommended = None
            for i in self.menu:
                if any(tag in keywords for tag in i.get("tags", [])):
                    recommended = i["name"]
                    break
            if not recommended:
                recommended = self.recommender.recommend(text)
            state.last_item = recommended
            return f"I recommend trying: {recommended}"

        # Price
        if intent == "ask_price":
            item = self.ner.get_item(text)
            if item not in [i['name'] for i in self.menu] and state.last_item:
                item = state.last_item
            price = next((i["price"] for i in self.menu if i["name"] == item), None)
            if price:
                return f"The price of {item} is ${price}"
            else:
                return "Which item's price would you like?"

        # Goodbye
        if intent == "goodbye":
            if state.order:
                return state.get_order_summary() + "\nThank you! Have a nice day."
            return "Thank you! Have a nice day."

        # Handle vague references
        if "it" in text.lower() or "that" in text.lower():
            if state.last_item:
                return f"Do you want to order {state.last_item}? Please specify quantity."
            return "Which item are you referring to?"

        return "Sorry, I didn’t understand. Could you rephrase?"
