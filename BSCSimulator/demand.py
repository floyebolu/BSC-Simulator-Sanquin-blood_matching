import os

import numpy as np
import pandas as pd


class Demand:

    def __init__(self, antigens=None, data=None):
        self.antigens = antigens
        self.data = data
        pass

    def demand(self) -> np.ndarray:
        choices = self.data.iloc[:,0]
        probabilities = self.data.iloc[:,1]
        result = np.random.choice(choices, p=probabilities)
        return np.array(result)


if __name__ == '__main__':
    np.random.seed(20220228)
    blood_requests_grouped = os.path.realpath('data/blood_requests_grouped.csv')
    brg_df = pd.read_csv(blood_requests_grouped)
    brg_s = brg_df.iloc[:,0].apply(lambda x: x.split(";"))
    brg_df.full_req_sorted = brg_s
    tot = brg_df.loc[:, ['2018 - 2019', '2019 - 2020']].sum().to_numpy()
    temp =  brg_df.loc[:, ['2018 - 2019', '2019 - 2020']] / tot
    temp = temp.rename(columns={'2018 - 2019': 'f_2018', '2019 - 2020': 'f_2019'})
    brg_df = pd.concat([brg_df,temp], axis=1)    
    brg_df = brg_df[['full_req_sorted', 'f_2018', 'f_2019','2018 - 2019', '2019 - 2020']]

    demand = Demand(data=brg_df)
    for _ in range(5):
        print(demand.demand())

    pass
