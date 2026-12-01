import os
import sys
import joblib
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    model_dir = os.path.join(ROOT, "models")
    decoder = joblib.load(os.path.join(model_dir, "decoder_model.pkl"))
    encoder = joblib.load(os.path.join(model_dir, "encoder.pkl"))
    categories = list(encoder.categories_[0])
    print("Categories:", ", ".join(map(str, categories)))
    category = input("Enter a category: ").strip()
    if category not in categories:
        print("Category not found in the currently trained model."); return
    encoded = encoder.transform([[category]])[0]
    print("One-hot vector:", encoded.tolist())
    noise_level = float(input("Noise level (0 to 0.5): "))
    if not 0 <= noise_level <= 0.5:
        print("Noise level must be between 0 and 0.5."); return
    noisy = np.clip(encoded + np.random.normal(0, noise_level, len(encoded)), 0, 1)
    print("Input vector:", noisy.tolist())
    result = decoder.safe_decode(noisy)
    print("Status:", result["status"]); print("Decoded category:", result["prediction"])
    print("Confidence:", f"{result['confidence']*100:.2f}%"); print("Message:", result["message"])

if __name__ == "__main__": main()
