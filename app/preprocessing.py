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