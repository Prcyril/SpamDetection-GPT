# models/__init__.py

# from .nb_spam     import NBSpam
from .hf_nb_spam  import HFSpamNB
# from .ts_spam     import SpamTS


# Add other models here
_MODEL_MAP = {
    "naive_bayes": HFSpamNB,

}

# exception : when no model exists
class UnknownModel(Exception):
    pass

def predict(name: str, text: str, explain: bool = False):
    cls = _MODEL_MAP.get(name)
    if cls is None:
        raise UnknownModel(name)
    return cls.predict(text, explain)
