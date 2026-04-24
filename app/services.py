from app.preprocessing import TextPreprocessor
from app.model import FakeNewsModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from app.utils import log_time


class FakeNewsService:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.model = FakeNewsModel()
        self.is_trained = False

    @log_time
    def train(self, texts, labels):
        if not texts or not labels:
            raise ValueError("Empty dataset provided")

        # 🔹 Preprocess
        processed = [self.preprocessor.clean(t) for t in texts]

        # 🔹 Train / Test split
        X_train, X_test, y_train, y_test = train_test_split(
            processed, labels, test_size=0.2, random_state=42
        )

        # 🔹 Train model
        self.model.train(X_train, y_train)

        # 🔹 Evaluate
        preds = [self.model.predict(t) for t in X_test]
        acc = accuracy_score(y_test, preds)
        print(classification_report(y_test, preds))
        print(f"✅ Model Accuracy: {acc:.4f}")
        

        # 🔹 Save model
        self.model.save()
        self.is_trained = True

    def load_model(self):
      try:
          self.model.load()
          self.is_trained = True
          
      except Exception:
          self.is_trained = False

    def predict(self, text: str):
        if not self.is_trained:
            raise RuntimeError("Model is not trained or loaded")

        if not text or not isinstance(text, str):
            raise ValueError("Invalid input text")

        clean = self.preprocessor.clean(text)
        prediction = self.model.predict(clean)
        proba = self.model.predict_proba(clean)
        confidence = max(proba)

        # 🔹 SWAP THE LOGIC HERE: 
        # In most datasets: 0 is REAL, 1 is FAKE
        label = "REAL" if prediction == 0 else "FAKE"

        return {
            "prediction": int(prediction),
            "label": label,
            "confidence":float(confidence)
        }