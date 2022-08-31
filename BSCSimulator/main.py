import os

import numpy as np
import pandas as pd

from .experiments import exp1, exp2, exp3


RANDOM_SEED = 20220228


def main():
    # exp1()
    # exp2(['Limited', 'Extended'])
    exp3(['Extended'])
    return

if __name__ == "__main__":
    main()
