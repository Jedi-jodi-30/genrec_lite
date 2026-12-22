import numpy as np


class RandomRanker:
    name = "random"

    def score(self, data):
        return np.random.default_rng(0).random(data.candidates.shape)


class PopularityRanker:
    name = "popularity"

    def score(self, data):
        return data.popularity[data.candidates]
