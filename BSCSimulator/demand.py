import os

import numpy as np
import pandas as pd


class Demand:

    def __init__(self, antigens=None, data=None):
        self.antigens = antigens
        self.data = data

    def demand(self) -> np.ndarray:
        choices = self.data.iloc[:,0]
        probabilities = self.data.iloc[:,1]
        result = np.random.choice(choices, p=probabilities)
        return np.array(result)


if __name__ == '__main__':
    pass
