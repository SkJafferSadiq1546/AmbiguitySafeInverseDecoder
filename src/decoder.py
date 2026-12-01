import numpy as np
from sklearn.ensemble import RandomForestClassifier

class AmbiguitySafeDecoder:
    """A category-agnostic decoder with validation and abstention."""
    def __init__(self, n_estimators=200, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state,
            class_weight="balanced", n_jobs=-1
        )
        self.is_trained = False
        self.n_features_ = None

    def train(self, X, y):
        self.model.fit(X, y)
        self.n_features_ = X.shape[1]
        self.is_trained = True
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_probabilities(self, X):
        return self.model.predict_proba(X)

    def safe_decode(self, vector, ambiguity_threshold=0.10,
                    confidence_threshold=0.60):
        if not self.is_trained:
            raise RuntimeError("Train the decoder before decoding.")
        raw = np.asarray(vector, dtype=float)
        if raw.ndim != 1 or raw.size != self.n_features_:
            return self._invalid("Vector length does not match the trained category vocabulary.")
        if not np.all(np.isfinite(raw)):
            return self._invalid("Vector contains NaN or infinite values.")
        if np.any(raw < 0) or np.any(raw > 1):
            return self._invalid("Vector values must be between 0 and 1.")
        if np.allclose(raw, 0):
            return self._invalid("All-zero vector: no category is represented.")
        # A strict binary multi-hot vector violates the one-hot structure.
        if np.all(np.isclose(raw, 0) | np.isclose(raw, 1)) and np.count_nonzero(np.isclose(raw, 1)) > 1:
            return self._invalid("Multi-hot vector: more than one category position is active.")
        # Exact one-hot input can be decoded directly from the model's learned class order.
        if np.all(np.isclose(raw, 0) | np.isclose(raw, 1)) and np.count_nonzero(np.isclose(raw, 1)) == 1:
            index = int(np.flatnonzero(np.isclose(raw, 1))[0])
            classes = list(self.model.classes_)
            if index < len(classes):
                prediction = str(classes[index])
                remaining = [c for c in classes if str(c) != prediction]
                second = remaining[0] if remaining else "None"
                return {"status":"SAFE", "prediction":prediction, "confidence":1.0,
                        "second_best":str(second), "second_confidence":0.0,
                        "difference":1.0, "message":"Valid one-hot vector decoded directly."}
        probabilities = self.model.predict_proba(raw.reshape(1, -1))[0]
        classes = self.model.classes_
        order = np.argsort(probabilities)[::-1]
        best_i = int(order[0]); second_i = int(order[1])
        best_p = float(probabilities[best_i]); second_p = float(probabilities[second_i])
        difference = best_p - second_p
        best = str(classes[best_i]); second = str(classes[second_i])
        if best_p < confidence_threshold:
            status, message = "AMBIGUOUS", "Prediction confidence is below the required threshold."
            prediction = None
        elif difference < ambiguity_threshold:
            status, message = "AMBIGUOUS", "The top two category scores are too close."
            prediction = None
        else:
            status, message, prediction = "SAFE", "Prediction is sufficiently confident and separated.", best
        return {"status":status, "prediction":prediction, "top_candidate":best,
                "confidence":best_p, "second_best":second,
                "second_confidence":second_p, "difference":difference,
                "message":message, "classes":classes, "probabilities":probabilities}

    @staticmethod
    def _invalid(message):
        return {"status":"INVALID", "prediction":None, "top_candidate":None,
                "confidence":0.0, "second_best":None, "second_confidence":0.0,
                "difference":0.0, "message":message, "classes":[], "probabilities":[]}
