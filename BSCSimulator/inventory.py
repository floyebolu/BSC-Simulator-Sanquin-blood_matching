import numpy as np
from numpy.typing import ArrayLike

DEFAULT_SHELF_LIFE = 35


class Inventory:

    def __init__(self, shelf_life=DEFAULT_SHELF_LIFE, starting_inventory=0) -> None:
        self.shelf_life = shelf_life
        # Columns: ID, antigen vector, date bled
        self.store = np.empty(shape=(0, 3), dtype=int)
        self.expired = np.empty(shape=(0, 3), dtype=int)
        self._start_date = 0
        self.current_date = self._start_date
        self.init_stock = starting_inventory

    def tick(self):
        self.current_date += 1

    def add_to_store(self, units: ArrayLike):
        _units = np.atleast_2d(units)
        if _units.size <= 0:
            return
        self.store = np.vstack((self.store, _units))

    def remove_from_store(self, units: ArrayLike):
        units = np.atleast_2d(units)
        _not_i = np.isin(self.store[:, 0], units[:, 0], assume_unique=True, invert=True)
        # i = False
        # for unit in units:
        #    i += self.store[:, 0] == unit[0]
        # not_i = i == False
        self.store = self.store[_not_i, :]

    def units_younger_than(self, age: int):
        i = self.store[:, 2] > self.current_date - age
        return self.store[i, :]

    def units_older_than(self, age: int):
        i = self.store[:, 2] < self.current_date + 1 - age
        return self.store[i, :]

    def remove_expired_units(self):
        expired = self.units_older_than(self.shelf_life - 1)
        if expired.size == 0:
            return
        self.expired = np.vstack((self.expired, expired))
        self.store = self.units_younger_than(self.shelf_life + 1)

    def initialise_inventory(self, supply, rng):
        stock = supply(self.init_stock, rng)
        self.add_to_store(stock)
