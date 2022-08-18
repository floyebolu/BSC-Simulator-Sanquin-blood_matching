import os

import numpy as np
import pandas as pd
from scipy.stats import poisson

from . import Antigens, Demand, Supply
from .experiments import exp1, exp2, exp3
from .inventory import Inventory
from .matching import MatchingArea
from .simulator import Simulation


RANDOM_SEED = 20220228


def main():
    # simple_simulation()
    # simulator_simple()
    # exp1()
    # exp2(['Limited', 'Extended'])
    exp3(['Extended'])
    return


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
            y += [_x + '+' if _x == 'A' or _x == 'B' else _x for _x in x]
        return y

    brg_s = brg_df.iloc[:, 0].apply(split_AB)
    brg_df.full_req_sorted = brg_s
    tot = brg_df.loc[:, ['2018 - 2019', '2019 - 2020']].sum().to_numpy()
    temp = brg_df.loc[:, ['2018 - 2019', '2019 - 2020']] / tot
    temp = temp.rename(columns={'2018 - 2019': 'f_2018', '2019 - 2020': 'f_2019'})
    brg_df = pd.concat([brg_df, temp], axis=1)
    brg_df = brg_df[['full_req_sorted', 'f_2018', 'f_2019', '2018 - 2019', '2019 - 2020']]
    return brg_df, antigens


def simple_simulation(warm_up_period=50, demand_period=125, cool_down_period=25, num_donors_per_day=5,
                      num_requests_per_day=2, stochastic=False):
    np.random.seed(RANDOM_SEED)

    data, antigen_list = demand_setup_script()
    antigens = Antigens(antigen_list)
    demand = Demand(antigens, data)
    supply = Supply(antigens, data)
    matching = MatchingArea(antigens=antigens)
    inventory = Inventory(35)

    tick = [demand, supply, matching, inventory]

    total_horizon = warm_up_period + demand_period + cool_down_period

    for d in range(total_horizon):
        day = d + 1
        for tock in tick:
            tock.current_date += 1
        print(f"Today's date: Day {day:02d}.")
        inventory.remove_expired_units()
        num_donors = np.random.poisson(num_donors_per_day) if stochastic else num_donors_per_day
        donated_units = supply.supply(num_donors)
        inventory.add_to_store(donated_units)
        if warm_up_period < day <= (warm_up_period + demand_period):
            print(f'Entering Matching Area.')
            num_requests = np.random.poisson(num_requests_per_day) if stochastic else num_requests_per_day
            new_requests = demand.demand(num_requests)
            matching.receive_new_requests(new_requests)
            matching.get_inventory(inventory)
            todays_match = matching.default_matching()
            print(f'Todays matches are:\n{todays_match}.')
            for m in todays_match:
                # print(antigens.convert_to_binarray(m[3:]))
                print(antigens.convert_to_symbols(m[3:]))
            matching.update_matches()
            matching.push_update_to_inventory(inventory)
            matching.remove_matched_requests()
        print('\n')

    # Uncomment next line to print the number of matches completed
    # print(f'Number of successful matches was {len(matching.matches)}')

    # Uncomment next line to print the list of expired blood units.
    # print('Expired units\n', inventory.expired)
    return matching, inventory, antigens


def simulator_simple():
    data, antigen_list = demand_setup_script()
    num_demand = poisson(2)
    num_supply = poisson(5)
    antigens = Antigens(antigen_list)
    demand = Demand(antigens, data, num_demand)
    supply = Supply(antigens, data, num_supply)
    matching = MatchingArea(antigens=antigens)
    # matching = MatchingArea(algo='transport', antigens=antigens,)
    inventory = Inventory(35)

    tick = [demand, supply, matching, inventory]
    rng = np.random.default_rng(RANDOM_SEED)
    sim = Simulation(None, antigens, demand, supply, matching, inventory, 50, 200, 25, tick, rng)
    sim.simulate()
    return sim


if __name__ == "__main__":
    main()
