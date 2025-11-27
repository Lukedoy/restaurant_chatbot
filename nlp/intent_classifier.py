import json
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score
from nlp.cleaner import clean_text

class IntentModels:
    def __init__(self, intents_path="data/intents.json"):
        with open(intents_path) as f:
            intents = json.load(f)
        X, y = [], []
        for intent, examples in intents.items():
            for ex in examples:
                X.append(clean_text(ex))
                y.append(intent)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.vectorizer = TfidfVectorizer()
        self.X_train_vec = self.vectorizer.fit_transform(self.X_train)
        self.X_test_vec = self.vectorizer.transform(self.X_test)

        # Models
        self.lr = LogisticRegression(max_iter=300)
        self.rf = RandomForestClassifier(n_estimators=200)
        self.nn = MLPClassifier(hidden_layer_sizes=(50,), max_iter=500)

    def train_all(self):
        self.lr.fit(self.X_train_vec, self.y_train)
        self.rf.fit(self.X_train_vec, self.y_train)
        self.nn.fit(self.X_train_vec, self.y_train)

        # Save models
        pickle.dump(self.lr, open("models/lr_model.pkl", "wb"))
        pickle.dump(self.rf, open("models/rf_model.pkl", "wb"))
        pickle.dump(self.nn, open("models/nn_model.pkl", "wb"))
        pickle.dump(self.vectorizer, open("models/vectorizer.pkl", "wb"))
        print("✔ All models trained and saved!")

    def evaluate(self):
        models = {"LogisticRegression": self.lr, "RandomForest": self.rf, "NeuralNetwork": self.nn}
        for name, model in models.items():
            y_pred = model.predict(self.X_test_vec)
            print(f"\n{name} Results:")
            print(classification_report(self.y_test, y_pred))
