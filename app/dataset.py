# app/dataset_builder.py
import pandas as pd
import numpy as np

class DatasetBuilder:
    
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
    
    def load_kaggle_dataset(self, fake_path="data/Fake.csv", true_path="data/True.csv"):
        """
        Load original Kaggle dataset (2016-2017)
        Label: 0 = REAL, 1 = FAKE (in your original code)
        """
        print("📊 Loading original Kaggle dataset...")
        fake_df = pd.read_csv(fake_path)
        true_df = pd.read_csv(true_path)
        
        # Note: In your original: fake=1, real=0
        fake_df["label"] = 1  # fake
        true_df["label"] = 0  # real
        
        df = pd.concat([fake_df, true_df], ignore_index=True)
        df = df[["text", "label"]]
        df = df.dropna()
        df = df.sample(frac=1).reset_index(drop=True)
        
        print(f"✅ Loaded {len(df)} articles ({df['label'].sum()} FAKE, {len(df)-df['label'].sum()} REAL)")
        
        texts = df["text"].astype(str).tolist()
        labels = df["label"].tolist()
        
        return texts, labels
    
    def load_combined_dataset(self, use_welfake=True):
        """
        Load either WELFake or fallback to Kaggle
        """
        try:
            if use_welfake:
                return self.load_welfake_dataset()
            else:
                return self.load_kaggle_dataset()
        except FileNotFoundError:
            print("⚠️ WELFake dataset not found. Falling back to Kaggle dataset...")
            return self.load_kaggle_dataset()