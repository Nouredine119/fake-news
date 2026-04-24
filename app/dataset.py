import pandas as pd

class DatasetBuilder:

    def load_kaggle_dataset(self, fake_path="data/Fake.csv", true_path="data/True.csv"):
        # Load datasets
        fake_df = pd.read_csv(fake_path)
        true_df = pd.read_csv(true_path)

        # Add labels
        fake_df["label"] = 0  # fake
        true_df["label"] = 1  # real

        # Combine
        df = pd.concat([fake_df, true_df], ignore_index=True)

        # Use only text column
        df = df[["text", "label"]]

        # Shuffle dataset
        df = df.sample(frac=1).reset_index(drop=True)

        texts = df["text"].astype(str).tolist()
        labels = df["label"].tolist()

        return texts, labels

