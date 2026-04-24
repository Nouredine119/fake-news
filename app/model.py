from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

class FakeNewsModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
        self.model = LogisticRegression(max_iter=1000)

    def train(self, texts, labels):
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)
        

    def predict(self, text):
        X = self.vectorizer.transform([text])
        return self.model.predict(X)[0]
    
    def predict_proba(self, text):
        """Return probability scores for both classes"""
        X = self.vectorizer.transform([text])
        return self.model.predict_proba(X)[0]
    
    def save(self, path="model.pkl"):
        joblib.dump((self.model, self.vectorizer), path)

    def load(self, path="model.pkl"):
        self.model, self.vectorizer = joblib.load(path)