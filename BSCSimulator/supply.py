import os

import numpy as np
from numba import jit


class Supply:

    def __init__(self, antigens=None, data=None, num_units_rv=None, antigen_string=True):
        self.antigens = antigens
        self.data = data
        self.current_date = 0
        self._unit_id_ticker = 0
        self.num_units_dist = num_units_rv
        self.antigen_string = antigen_string
        self.total_donated_units = 0
        self._supply_choices = self.data.iloc[:, 0].to_numpy()
        self._supply_probabilities = self.data.iloc[:, 1].to_numpy()
        # TODO: track how much supply has been generated/keep table of all units created

    def tick(self):
        self.current_date += 1

    #@jit
    def _supply(self, rng=None) -> np.ndarray:
        #choices = self.data.iloc[:, 0]
        #probabilities = self.data.iloc[:, 1]
        choices = self._supply_choices
        probabilities = self._supply_probabilities        
        rng = np.random if rng is None else rng
        result = rng.choice(choices, p=probabilities)
        return np.array(result)

    def supply(self, num_units=None, rng=None):
        if num_units is None and self.num_units_dist is None:
            num_units = 1
        elif num_units is None and self.num_units_dist is not None:
            num_units = self.num_units_dist.rvs(random_state=rng)

        if self.antigen_string:
            result = ((self._unit_id_ticker + i, self.antigens.convert_to_int(self._supply(rng),
                    base='neg'), self.current_date) for i in range(num_units))
        else:
            result = ((self._unit_id_ticker + i, self._supply(rng), self.current_date) for i in range(num_units))
        result = tuple(result)
        self._unit_id_ticker += num_units
        self._add_to_total_supply(result)
        return result

    def _add_to_total_supply(self, units):
        self.total_donated_units += len(units)


if __name__ == '__main__':
    pass
