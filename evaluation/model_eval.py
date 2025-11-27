from nlp.intent_classifier import IntentModels

models = IntentModels()
models.train_all()
models.evaluate()  # prints classification reports for all 3 models
