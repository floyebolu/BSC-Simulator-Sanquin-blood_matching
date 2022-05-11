import pandas as pd
import numpy as np


DEFAULT_SHELF_LIFE = 45


class Inventory:

    def __init__(self, shelf_life=DEFAULT_SHELF_LIFE) -> None:
        self.shelf_life = shelf_life
        self.store = np.ndarray(shape=(0,3),dtype=int) # Columns: ID, antigen vector, date bled
        self._start_date = 0

    def add_to_store()
