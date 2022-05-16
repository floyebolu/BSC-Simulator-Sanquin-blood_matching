import os

import numpy as np
import pandas as pd

from . import Demand


RANDOM_SEED = 20220228
np.random.seed(RANDOM_SEED)


def demand_setup_script():
    blood_requests_grouped = os.path.realpath('data/blood_requests_grouped.csv')
    brg_df = pd.read_csv(blood_requests_grouped)
    brg_s = brg_df.iloc[:, 0].apply(lambda x: x.split(";"))
    brg_df.full_req_sorted = brg_s
    tot = brg_df.loc[:, ['2018 - 2019', '2019 - 2020']].sum().to_numpy()
    temp = brg_df.loc[:, ['2018 - 2019', '2019 - 2020']] / tot
    temp = temp.rename(columns={'2018 - 2019': 'f_2018', '2019 - 2020': 'f_2019'})
    brg_df = pd.concat([brg_df, temp], axis=1)
    brg_df = brg_df[['full_req_sorted', 'f_2018', 'f_2019', '2018 - 2019', '2019 - 2020']]

    demand = Demand(data=brg_df)
    for _ in range(5):
        print(demand.demand())

def main():

    pass


if __name__ == "__main__":
    main()
