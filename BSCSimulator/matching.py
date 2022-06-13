"""Classes for matching platform/area and algorithms."""

import numpy as np

from .antigen import Antigens, bnot


class MatchingArea:

    def __init__(self, algo=None, antigens: Antigens = None) -> None:
        self.current_date = 0
        self.matches = np.empty((0, 5), dtype=int)  # ID demand, supply, date, type demand, supply
        self.pending_requests = np.empty(shape=(0, 4), dtype=int)  # 4th column = matched or not
        self.copy_of_inventory = None
        self.matching_algo = None
        self.antigens = antigens
        self._todays_matches = None

    def tick(self):
        self.current_date += 1

    def remove_matched_requests(self):
        i = self.pending_requests[:, 3] == 0
        self.pending_requests = self.pending_requests[i]

    def get_inventory(self, inventory):
        store = inventory.store.copy()
        self.copy_of_inventory = store

    def receive_new_requests(self, demand):
        demand = np.atleast_2d(demand)
        if demand.size <= 0:
            return
        if demand.shape[1] < self.pending_requests.shape[1]:
            padding_shape = (demand.shape[0], self.pending_requests.shape[1] - demand.shape[1])
            padding = np.zeros(padding_shape, dtype=int)
            demand = np.hstack((demand, padding))
        self.pending_requests = np.vstack((self.pending_requests, demand))

    def default_matching(self):
        matches = []
        free_inventory = np.full(len(self.copy_of_inventory), True)
        inv_index = np.arange(len(free_inventory))
        for i, request in enumerate(self.pending_requests):
            antigen_compatibility = bnot(request[1], self.antigens.mask) & self.copy_of_inventory[:, 1]
            compatibility = antigen_compatibility < 2 ** (self.antigens.vector_length - 3)  # Minus 3 for ABD antigens
            avail_and_compat = compatibility & free_inventory
            if not avail_and_compat.any():
                continue
            self.pending_requests[i, 3] = 1
            ind = inv_index[avail_and_compat][0]
            matched_unit = self.copy_of_inventory[avail_and_compat][0]
            free_inventory[ind] = False
            matches.append([request[0], matched_unit[0], self.current_date, request[1], matched_unit[1]])
        self._todays_matches = np.array(matches)
        return matches

    def update_matches(self):
        if self._todays_matches.size > 0:
            self.matches = np.vstack((self.matches, self._todays_matches))
        return self.matches

    def push_update_to_inventory(self, inventory):
        if self._todays_matches.size <= 0:
            return
        matched_units = [self.copy_of_inventory[self.copy_of_inventory[:, 0] == id].flatten()
                         for id in self._todays_matches[:, 1]]
        inventory.remove_from_store(matched_units)
