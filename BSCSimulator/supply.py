import os

import numpy as np
import pandas as pd


class Supply:

    def __init__(self, antigens=None, data=None):
        self.antigens = antigens
        self.data = data
        self.current_date = 0
        self._unit_id_ticker = 0

    def tick(self):
        self.current_date += 1

    def _supply(self, rng=None) -> np.ndarray:
        choices = self.data.iloc[:, 0]
        probabilities = self.data.iloc[:, 1]
        rng = np.random if rng is None else rng
        result = rng.choice(choices, p=probabilities)
        return np.array(result)

    def supply(self, num_units=1, rng=None):
        result = ((self._unit_id_ticker + i, self.antigens.convert_to_int(self._supply(rng),
                  base='neg'), self.current_date) for i in range(num_units))
        result = tuple(result)
        self._unit_id_ticker += num_units
        return result


if __name__ == '__main__':
    pass
