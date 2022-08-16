import numpy as np


class Demand:

    def __init__(self, antigens=None, data=None, num_requests_rv=None, num_units_rv=None, antigen_string=True):
        self.antigens = antigens
        self.data = data
        self.current_date = 0
        self._request_id_ticker = 0
        self.num_requests_dist = num_requests_rv
        self.num_units_dist = num_units_rv
        self.antigen_string = antigen_string
        self.total_requested_units = 0
        self._demand_choices = self.data.iloc[:, 0].to_numpy()
        self._demand_probabilities = self.data.iloc[:, 1].to_numpy()
        # TODO: Track how much demand has been generated/keep record of everything generated

    def tick(self):
        self.current_date += 1

    # @jit(nopython=False)
    def _demand(self, rng=None, units=None) -> np.ndarray:
        # choices = self.data.iloc[:, 0]
        # probabilities = self.data.iloc[:, 1]
        choices = self._demand_choices
        probabilities = self._demand_probabilities
        rng = np.random if rng is None else rng
        result = rng.choice(choices, p=probabilities)
        if self.antigen_string:
            return np.array(result)
        elif units is None and self.num_units_dist is None:
            return np.array(result), 1
        elif units is None and self.num_units_dist is not None:
            return np.array(result), self.num_units_dist.rvs(random_state=rng)

    def demand(self, num_requests=None, rng=None):
        if num_requests is None and self.num_requests_dist is None:
            num_requests = 1
        elif num_requests is None and self.num_requests_dist is not None:
            num_requests = self.num_requests_dist.rvs(random_state=rng)

        if self.antigen_string:
            # TODO: Needs to also generate number of units needed per request
            result = ((self._request_id_ticker + i, self.antigens.convert_to_int(self._demand(rng),
                                                                                 base='pos'), self.current_date) for i
                      in range(num_requests))
        else:
            result = ((self._request_id_ticker + i, *self._demand(rng), self.current_date) for i in range(num_requests))
        result = tuple(result)
        self._request_id_ticker += num_requests
        self._add_to_total_demand(result)
        return result

    # @jit(nopython=False)
    def _add_to_total_demand(self, demands):
        demands = np.atleast_2d(demands)
        if demands.shape[1] == 3:
            units = len(demands)
        elif demands.shape[1] == 4:
            units = demands[:, 2].sum()
        self.total_requested_units += units


if __name__ == '__main__':
    pass
