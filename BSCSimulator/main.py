import os

import numpy as np
import pandas as pd

from . import Antigens, Demand, Supply
from .matching import MatchingArea
from .inventory import Inventory


RANDOM_SEED = 20220228
np.random.seed(RANDOM_SEED)


def demand_setup_script():
    blood_requests_grouped = os.path.realpath('data/blood_requests_grouped.csv')
    brg_df = pd.read_csv(blood_requests_grouped)
    antigens = ['A', 'B', 'C', 'Cw', 'D', 'E', 'Fya', 'Fyb', 'HbS', 'Jka', 'Jkb', 'Jsa',
                'K', 'Kpa', 'Lea', 'Leb', 'Lua', 'M', 'N', 'P1', 'S', 'U', 'c', 'e', 'k', 's']

    def split_AB(x):
        x = x.split(';')
        y = []
        if x[0] == 'AB':
            y.append('A+')
            y.append('B+')
            y += [_x for _x in x[1:]]
        elif 'O' in x:
            y.append('A-')
            y.append('B-')
            y += [_x for _x in x if _x != 'O']
        else:
            y += [_x + '+' if _x == 'A' or _x =='B' else _x for _x in x]
        return y

    brg_s = brg_df.iloc[:, 0].apply(split_AB)
    brg_df.full_req_sorted = brg_s
    tot = brg_df.loc[:, ['2018 - 2019', '2019 - 2020']].sum().to_numpy()
    temp = brg_df.loc[:, ['2018 - 2019', '2019 - 2020']] / tot
    temp = temp.rename(columns={'2018 - 2019': 'f_2018', '2019 - 2020': 'f_2019'})
    brg_df = pd.concat([brg_df, temp], axis=1)
    brg_df = brg_df[['full_req_sorted', 'f_2018', 'f_2019', '2018 - 2019', '2019 - 2020']]
    return brg_df, antigens


def main():

    pass


if __name__ == "__main__":
    main()
