import numpy as np
from sentence_transformers import CrossEncoder


class BaselineMatcher:
    def __init__(self, model_name, device="cuda", batch_size=64):
        self.model = CrossEncoder(model_name, device=device)
        self.batch_size = batch_size

    def rank(self, resume_text, vacancy_texts, top_k=None):
        pairs = [(resume_text, text) for text in vacancy_texts]
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        order = np.argsort(scores)[::-1]
        if top_k is not None:
            order = order[:top_k]
        return order.tolist(), [float(scores[i]) for i in order]
