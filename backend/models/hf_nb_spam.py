# models/hf_nb_spam.py
# demo hugging face model for checking functionality
# fully from chat_gpt

# model reference
# https://huggingface.co/spaces/Beasto/SpamClassifierNaiveBayes/tree/main

from huggingface_hub import hf_hub_download , list_repo_files
from .base import Model
import joblib
import numpy as np
from pathlib import Path

class HFSpamNB(Model):
    HF_REPO   = "Beasto/SpamClassifierNaiveBayes"   # 그대로
    VEC_FILE  = "tfidf_vectorizer.joblib"           # 그대로
    MODEL_FILE= "Naive_Bayes_Spam_Detection.joblib" # ★ 실제 이름

    _vec = _model = _classes = None

    @classmethod
    def name(cls):
        return "hf_nb_spam"

    @classmethod
    def load(cls, cache_dir: str | Path | None = None):

        # path check
        # print(list_repo_files("Beasto/SpamClassifierNaiveBayes", repo_type="space"))

        vec_path = hf_hub_download(repo_id=cls.HF_REPO,
                                   filename=cls.VEC_FILE,
                                   repo_type="space",
                                   cache_dir=cache_dir)

        mdl_path = hf_hub_download(repo_id=cls.HF_REPO,
                                   filename=cls.MODEL_FILE,
                                   repo_type="space",
                                   cache_dir=cache_dir)

        cls._vec = joblib.load(vec_path)
        cls._model = joblib.load(mdl_path)
        cls._classes = cls._model.classes_

    @classmethod
    def predict(cls, content: str, explain: bool = False):
        if cls._model is None:
            cls.load()
        X = cls._vec.transform([content])

        prob = cls._model.predict_proba(X)[0]
        idx = int(prob[1] > prob[0])


        #Modify the return format

        # label 0 => spam / else => ham
        res = {
            "label": str( "spam" if cls._classes[idx] == 1 else "ham" ),
            "confidence": float(prob[idx]),
        }

        if explain:
            rationale = cls._top_tokens(content)

            res["explanation"] = {"rationale": rationale}

            res["barData"] = [
                {"class": r["token"], "count": r["weight"]}
                for r in rationale
            ]

        return res

    # additional method for explanation
    @classmethod
    def _top_tokens(cls, text, k=5):
        vec = cls._vec.transform([text])
        diff = cls._model.feature_log_prob_[1] - cls._model.feature_log_prob_[0]
        ids = vec.nonzero()[1]
        contrib = diff[ids] * vec.data
        top = contrib.argsort()[-k:][::-1]
        vocab = np.array(cls._vec.get_feature_names_out())[ids[top]]
        scores = contrib[top]
        return [{"token": str(t), "weight": float(s)} for t, s in zip(vocab, scores)]
