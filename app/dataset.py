# app/dataset_builder.py
import pandas as pd
from app.utils import log_time

class DatasetBuilder:
    
    @log_time
    def load_welfake_dataset(self, path="data/WELFake_Dataset.csv"):
        """
        Load WELFake dataset - BEST OPTION
        Columns: Unnamed: 0, title, text, label
        Label: 0 = FAKE, 1 = REAL
        """
        print("📊 Loading WELFake dataset...")
        df = pd.read_csv(path)
        
        # Drop unnecessary columns
        if 'Unnamed: 0' in df.columns:
            df = df.drop(columns=['Unnamed: 0'])
        
        # Combine title and text for better context
        if 'title' in df.columns and 'text' in df.columns:
            df['text'] = df['title'].fillna('') + '. ' + df['text'].fillna('')
            df = df.drop(columns=['title'])
        
        # Remove any rows with missing text
        df = df.dropna(subset=['text'])
        df = df[df['text'].str.len() > 50]  # Remove very short entries
        
        # Keep only text and label
        df = df[['text', 'label']]
        
        # Shuffle
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"✅ Loaded {len(df)} articles ({df['label'].sum()} REAL, {len(df)-df['label'].sum()} FAKE)")
        
        texts = df["text"].astype(str).tolist()
        labels = df["label"].tolist()
        
        return texts, labels
    