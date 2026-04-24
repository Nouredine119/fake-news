import re

class TextPreprocessor:
      def __init__(self):
        self.stopwords = {
            "the","a","an","is","in","it","of","and","to","was","for",
            "on","are","as","at","be","by","this","with","from","or","but"
        }
      def clean(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()
      
      def extract_features_manual(self, text: str) -> dict:
        """Extra hand-crafted features."""
        exclamations = text.count("!")
        caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
        word_count = len(text.split())
        return {
            "exclamations": exclamations,
            "caps_ratio": round(caps_ratio, 4),
            "word_count": word_count,
        }