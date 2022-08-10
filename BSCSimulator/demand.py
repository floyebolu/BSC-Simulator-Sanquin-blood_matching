import os

import numpy as np
import pandas as pd


class Demand:

    def __init__(self, antigens=None, data=None, num_requests_rv=None, antigen_string=True):
        self.antigens = antigens
        self.data = data
        self.current_date = 0
        self._request_id_ticker = 0
        self.num_requests_dist = num_requests_rv
        self.antigen_string = antigen_string

    def tick(self):
        self.current_date += 1

    def _demand(self, rng=None) -> np.ndarray:
        choices = self.data.iloc[:, 0]
        probabilities = self.data.iloc[:, 1]
        rng = np.random if rng is None else rng
        result = rng.choice(choices, p=probabilities)
        return np.array(result)

    def demand(self, num_requests=None, rng=None):
        if num_requests is None and self.num_requests_dist is None:
            num_requests = 1
        elif num_requests is None and self.num_requests_dist is not None:
            num_requests = self.num_requests_dist.rvs(random_state=rng)

        if self.antigen_string:
            result = ((self._request_id_ticker + i, self.antigens.convert_to_int(self._demand(rng),
                      base='pos'), self.current_date) for i in range(num_requests))
        else:
            result = ((self._request_id_ticker + i, self._demand(rng), self.current_date) for i in range(num_requests))
        result = tuple(result)
        self._request_id_ticker += num_requests
        return result


if __name__ == '__main__':
    pass
