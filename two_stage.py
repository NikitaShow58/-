import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer


class TwoStageMatcher:
    def __init__(
        self,
        bi_encoder_name,
        cross_encoder_name,
        device="cuda",
        use_faiss_gpu=True,
        batch_size=64,
    ):
        self.bi = SentenceTransformer(bi_encoder_name, device=device)
        self.cross = CrossEncoder(cross_encoder_name, device=device)
        self.use_faiss_gpu = use_faiss_gpu
        self.batch_size = batch_size
        self.vacancy_texts = None
        self.index = None

    def build_index(self, vacancy_texts, batch_size=256):
        self.vacancy_texts = vacancy_texts
        emb = self.bi.encode(
            vacancy_texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype("float32")

        index = faiss.IndexFlatIP(emb.shape[1])
        if self.use_faiss_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        index.add(emb)
        self.index = index

    def rank(self, resume_text, top_k=20):
        query = self.bi.encode(
            [resume_text],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        scores, idx = self.index.search(query, top_k)
        idx = idx[0].tolist()
        candidates = [(resume_text, self.vacancy_texts[i]) for i in idx]

        rerank_scores = self.cross.predict(
            candidates,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        order = np.argsort(rerank_scores)[::-1]
        return [idx[i] for i in order], [float(rerank_scores[i]) for i in order]
