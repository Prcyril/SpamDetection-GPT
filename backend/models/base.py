from abc import ABC, abstractmethod
_REG = {}

class Model(ABC):
    @classmethod
    @abstractmethod
    def name(cls): ...

    @classmethod
    @abstractmethod
    def load(cls): ...

    @classmethod
    @abstractmethod
    def predict(cls, text): ...


def get(name):
    return _REG[name]
