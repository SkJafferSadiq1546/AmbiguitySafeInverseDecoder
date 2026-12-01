import argparse
import os
import sys
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_generator import load_categories, create_encoder, generate_training_data
from decoder import AmbiguitySafeDecoder

def train_for_column(dataframe, column, samples_per_category=300, random_state=42):
    categories = dataframe[column].dropna().astype(str).str.strip()
    categories = categories[categories != ""].drop_duplicates().to_numpy()
    if len(categories) < 2:
        raise ValueError("The selected column must contain at least two distinct values.")
    encoder = create_encoder(categories)
    X, y = generate_training_data(categories, encoder, samples_per_category=samples_per_category, random_state=random_state)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )
    decoder = AmbiguitySafeDecoder(random_state=random_state)
    decoder.train(X_train, y_train)
    accuracy = accuracy_score(y_test, decoder.predict(X_test))
    return encoder, decoder, {"accuracy": accuracy, "samples": len(X),
                              "categories": len(categories), "features": X.shape[1],
                              "report": classification_report(y_test, decoder.predict(X_test), zero_division=0)}

def main():
    parser = argparse.ArgumentParser(description="Train the ambiguity-safe decoder for a CSV category column.")
    parser.add_argument("--file", default=os.path.join(ROOT, "data", "categories.csv"))
    parser.add_argument("--column", default=None, help="Column name; defaults to the first column with at least two categories.")
    args = parser.parse_args()
    df = pd.read_csv(args.file)
    candidates = [c for c in df.columns if df[c].dropna().astype(str).nunique() >= 2]
    column = args.column or (candidates[0] if candidates else None)
    if column is None:
        raise ValueError("No column with at least two distinct values was found.")
    encoder, decoder, metrics = train_for_column(df, column)
    model_dir = os.path.join(ROOT, "models"); os.makedirs(model_dir, exist_ok=True)
    joblib.dump(decoder, os.path.join(model_dir, "decoder_model.pkl"))
    joblib.dump(encoder, os.path.join(model_dir, "encoder.pkl"))
    joblib.dump({"column": column, "categories": list(encoder.categories_[0])}, os.path.join(model_dir, "metadata.pkl"))
    print(f"Column: {column}\nCategories: {metrics['categories']}\nFeatures: {metrics['features']}\nSamples: {metrics['samples']}\nHoldout accuracy on generated noisy test vectors: {metrics['accuracy']:.4f}")
    print("Saved model, encoder and metadata in models/.")

if __name__ == "__main__":
    main()
