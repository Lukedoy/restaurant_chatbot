from nlp.intent_classifier import IntentModels

if __name__ == "__main__":
    models = IntentModels()
    models.train_all()
    models.evaluate()
