import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

def load_categories(file_path, column=None):
    """Load distinct non-empty category labels from a CSV column."""
    df = pd.read_csv(file_path)
    if df.empty:
        raise ValueError("The selected CSV file is empty.")
    if column is None:
        column = df.columns[0]
    if column not in df.columns:
        raise ValueError(f"Column '{column}' was not found in the dataset.")
    values = df[column].dropna().astype(str).str.strip()
    values = values[values != ""]
    categories = values.drop_duplicates().to_numpy()
    if len(categories) < 2:
        raise ValueError("Choose a column containing at least two distinct categories.")
    return categories

def create_encoder(categories):
    """Create a dynamic one-hot encoder for any category vocabulary."""
    try:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="error")
    except TypeError:  # compatibility with older scikit-learn
        encoder = OneHotEncoder(sparse=False, handle_unknown="error")
    encoder.fit(np.asarray(categories, dtype=str).reshape(-1, 1))
    return encoder

def generate_training_data(categories, encoder, samples_per_category=300,
                           min_noise=0.02, max_noise=0.35, random_state=42):
    """Create noisy vectors for every category using variable noise strengths."""
    rng = np.random.default_rng(random_state)
    X, y = [], []
    categories = np.asarray(categories, dtype=str)
    for category in categories:
        original = encoder.transform([[category]])[0]
        for _ in range(samples_per_category):
            noise_level = rng.uniform(min_noise, max_noise)
            noisy = np.clip(original + rng.normal(0, noise_level, len(original)), 0, 1)
            X.append(noisy)
            y.append(category)
    return np.asarray(X, dtype=float), np.asarray(y, dtype=str)
