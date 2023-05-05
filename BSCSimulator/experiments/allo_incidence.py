import datetime
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import randint

from BSCSimulator.antigen import Antigens
from BSCSimulator.demand import Demand
from BSCSimulator.inventory import Inventory
from BSCSimulator.matching import MatchingArea
from BSCSimulator.simulator import Simulation, SimulationManager
from BSCSimulator.supply import Supply
from BSCSimulator.util import ANTIGENS, abd_usability, list_of_permutations, pad_abd_phenotypes, population_phenotype


def load_rule_sets(filename) -> dict:
    """Loads rules

    Reads a JSON file and returns the dictionary representing the object in JSON file.
    :param filename: Filepath to JSON file.
    :return dict:
    """
    with open(filename) as f:
        a = json.load(f)
    return a


def load_immunogenicity(filename='BSCSimulator/experiments/immunogenicity.tsv') -> pd.DataFrame:
    """Loads immunogenicity data

    :param str filename: Filepath to TSV file, defaults to 'BSCSimulator/experiments/immunogenicity.tsv'
    :return: Immunogenicity data as a pandas DataFrame
    """
    df = pd.read_csv(filename, sep='\t')
    return df


def load_alloantibodies(filename: str = 'BSCSimulator/experiments/alloAb_frequencies.tsv') -> pd.DataFrame:
    """Loads alloantibodies data

    :param filename: Filepath to TSV file, defaults to 'BSCSimulator/experiments/alloAb_frequencies.tsv'
    :type filename: str
    :return: Alloantibodies data as a pandas DataFrame
    :type return: pd.DataFrame
    """
    df = pd.read_csv(filename, sep='\t')
    return df


def exp1(rule='ABOD', seed=8204628):
    """Experiment 1

    :param str rule: One of 'ABOD', 'Limited', or 'Extended'
    :param int seed: Seed for random number generator, defaults to 8204628
    :return:
    """
    matching_rules = load_rule_sets('BSCSimulator/experiments/matching_rules.json')['MATCHING_RULES']
    matching_antigens = matching_rules[rule]['antigen_set']
    donor_data = population_phenotype(ANTIGENS, 0.01)
    patient_data = population_phenotype(ANTIGENS, 1.0)
    data = (donor_data, patient_data)

    # appointments = randint(33,34)
    appointments = randint(4, 5)
    # units_per_appointment = randint(10,11)
    units_per_appointment = randint(2, 3)
    # stock = randint(30_000,30_001)
    stock = randint(24, 25)

    antigens = Antigens(ANTIGENS, rule=matching_antigens)
    df = load_immunogenicity()
    antigens.allo_risk = df[antigens.antigen_index[3:]].to_numpy().flatten()

    demand = Demand(antigens, patient_data, appointments, units_per_appointment, antigen_string=False)
    supply = Supply(antigens, donor_data, stock, antigen_string=False)
    matching = MatchingArea(algo='transport', antigens=antigens, matching_rule=rule)
    inventory = Inventory(35)

    tick = [demand, supply, matching, inventory]
    rng = np.random.default_rng(seed)
    sim = Simulation(None, antigens, demand, supply, matching, inventory, 0, 1, 0, tick, rng)
    sim.simulate()
    print(matching.matches_costs)
    print(antigens.convert_to_full_symbols(matching.matches[:, 3]))
    print()
    print(antigens.convert_to_full_symbols(matching.matches[:, 4]))
    return sim


def exp2(rules, seed=0xBE_BAD_BAE, cpus=1, use_dummy_demand=False):
    """Experiment 2 - One-day simulation

    :param list rules: List of rules to run in experiment
    :param int seed: Seed for RNG, defaults to 0xBE_BAD_BAE
    :param int cpus: Number of concurrent CPUs to use
    :param use_dummy_demand:
    :return: None
    """
    start_time = time.time()
    start_datetime = datetime.datetime.now().strftime('%Y%m%d-%H-%M')
    print(f'\n###\nStarting Experiment 2 at {start_datetime} with rules:')
    for rule in rules:
        print(rule)
    print()
    matching_rules = load_rule_sets('BSCSimulator/experiments/matching_rules.json')['MATCHING_RULES']
    donor_data = population_phenotype(ANTIGENS, 0.01, donor=True)
    patient_data = population_phenotype(ANTIGENS, 1.0)
    dummy_data = pad_abd_phenotypes(population_phenotype(ANTIGENS[:3], 0.01), len(ANTIGENS) - 3)
    allo_ab_data = load_alloantibodies()
    data = (donor_data, patient_data)
    immuno = load_immunogenicity()

    for rule in rules:
        matching_antigens = matching_rules[rule]['antigen_set']

        appointments = randint(33, 34)
        units_per_appointment = randint(10, 11)
        stock = randint(30_000, 30_001)
        _excess_supply = 3500 - 33 * 10

        warm_up = 0
        horizon = 1
        cool_down = 0

        replications = 15_000

        antigens = Antigens(ANTIGENS, rule=matching_antigens, allo_Abs=allo_ab_data.values.flatten())
        antigens.allo_risk = immuno[antigens.antigen_index[3:]].to_numpy().flatten()

        if not use_dummy_demand:
            dummy_data = None
            _excess_supply = 0
        demand = lambda: Demand(antigens, patient_data, appointments, units_per_appointment, antigen_string=False,
                                dummy_data=dummy_data, dummy_extra_demand=_excess_supply)
        supply = lambda: Supply(antigens, donor_data, stock, antigen_string=False)
        matching = lambda: MatchingArea(algo='transport', antigens=antigens, matching_rule=rule)
        inventory = lambda: Inventory(35)

        manager = SimulationManager(antigens, demand, supply, matching, inventory,
                                    warm_up, horizon, cool_down, replications, seed)
        if cpus > 1:
            manager.do_simulations_parallel(cpus)
        else:
            manager.do_simulations()
        # manager.do_simulations_parallel(15)
        manager.statistics()

        pad = [0, 0, 0]
        allo_padded = np.hstack(([pad, pad], np.vstack(manager.allo)))
        short_padded = np.full((2, len(ANTIGENS)), np.array(manager.shorts)[:, None])

        index = ['mismatch_avg', 'mismatch_stderr', 'allo_avg', 'allo_stderr', 'subs_avg', 'subs_stderr', 'short_avg',
                 'short_stderr']
        stacked = np.vstack((*manager.mismatches, allo_padded, *manager.subs, short_padded))
        df = pd.DataFrame(stacked, columns=ANTIGENS, index=index)

        now = datetime.datetime.now()
        folder = os.path.realpath('out/experiments/exp2/' + now.strftime('%Y%m%d'))
        os.makedirs(folder, exist_ok=True)

        file = os.path.join(folder, rule + now.strftime('%H-%M_output.tsv'))

        df.to_csv(file, sep='\t')

        cols = [' to '.join(com) for com in list_of_permutations(
            [('O-', 'O+', 'B-', 'B+', 'A-', 'A+', 'AB-', 'AB+')] * 2)]
        df3 = pd.DataFrame(manager.abo_cm, columns=cols)
        file3 = os.path.join(folder, rule + now.strftime('%H-%M_abocm.tsv'))
        df3.to_csv(file3, sep='\t')

        file4 = os.path.join(folder, rule + now.strftime('%H-%M_failures.json'))

        with open(file4, 'w+') as f4:
            json.dump(manager.failures, f4, indent=2)

        end_time = time.time()
        elapsed_mins = (end_time - start_time) / 60

        print(f'\nThe entire experiment took {elapsed_mins: .1f} minute(s).')

    print(f'\nThe output folder is at {folder}')


def exp2_figs(abod, limited, extended, prob_neg_phen=1, figsize=None):
    """Figures for Experiment 2

    :param abod:
    :param limited:
    :param extended:
    :param prob_neg_phen:
    :param figsize:
    :return:
    """

    abod_df = pd.read_csv(abod, sep='\t', index_col=0)
    limited_df = pd.read_csv(limited, sep='\t', index_col=0)
    extended_df = pd.read_csv(extended, sep='\t', index_col=0)

    labels_mismatch = ["A", "B", "D", "C", "c", "E", "e", "K", "k", "Fya", "Fyb", "Jka", "Jkb", "M", "N", "S", "s"]
    labels_allo = labels_mismatch[3:]
    x1 = np.arange(len(labels_mismatch))
    x2 = np.arange(len(labels_allo))
    width = 0.2

    x = [x2, x2, x2]
    met = ['mismatch', 'subs', 'allo']
    ylabel = ['Probability of of mismatch', 'Expected number of substitutions', 'Expected number of alloimmunisations']
    title = ['Mismatches in antigen-negative patients by antigen and matching rule',
             'Substitutions per unit transfused by antigen and matching rule',
             'Alloimmunisations by antigen and matching rule']
    # xticks = [labels_mismatch, labels_mismatch, labels_allo]
    xticks = [labels_allo, labels_allo, labels_allo]
    cols = xticks

    for i in range(len(x)):
        if met[i] == 'subs':
            _neg_phen = 1
        else:
            _neg_phen = prob_neg_phen
        # fig, ax = plt.subplots(figsize=(12, 8))
        fig, ax = plt.subplots(figsize=figsize)
        ax.bar(x[i] - width, abod_df.loc[met[i] + '_avg', cols[i]].to_numpy() / _neg_phen, width, label='ABOD',
               yerr=abod_df.loc[met[i] + '_stderr', cols[i]].to_numpy() / _neg_phen)
        ax.bar(x[i], limited_df.loc[met[i] + '_avg', cols[i]].to_numpy() / _neg_phen, width, label='Limited',
               yerr=limited_df.loc[met[i] + '_stderr', cols[i]].to_numpy() / _neg_phen)
        ax.bar(x[i] + width, extended_df.loc[met[i] + '_avg', cols[i]].to_numpy() / _neg_phen, width, label='Extended',
               yerr=extended_df.loc[met[i] + '_stderr', cols[i]].to_numpy() / _neg_phen)
        # ax.set_ylabel(ylabel[i], fontsize=14)
        ax.set_ylabel(ylabel[i])
        # ax.set_title(title[i], fontsize=18)
        ax.set_title(title[i])
        ax.set_xticks(x[i])
        # ax.set_xticklabels(xticks[i], fontsize=14)
        ax.set_xticklabels(xticks[i])
        ax.legend(bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout()
        plt.show()


def exp3(rules, anticipation=False, seed=0xBE_BAD_BAE, cpus=1, replications=60, weights=None):
    """Experiment 3 - Six-week simulation

    :param rules:
    :param anticipation:
    :param seed:
    :param cpus:
    :return: None
    """
    start_time = time.time()
    start_datetime = datetime.datetime.now().strftime('%Y%m%d-%H-%M')
    print(f'\n###\nStarting Experiment 3 at {start_datetime} with rules:')
    for rule in rules:
        print(rule)
    print()
    matching_rules = load_rule_sets('BSCSimulator/experiments/matching_rules.json')['MATCHING_RULES']
    donor_data = population_phenotype(ANTIGENS, 0.01, donor=True)
    patient_data = population_phenotype(ANTIGENS, 1.0)
    dummy_data = pad_abd_phenotypes(population_phenotype(ANTIGENS[:3], 0.01), len(ANTIGENS) - 3)
    allo_ab_data = load_alloantibodies()
    data = (donor_data, patient_data)
    immuno = load_immunogenicity()
    pre_compute_folder = os.path.realpath('out/experiments/exp3/precompute/')

    for rule in rules:
        matching_antigens = matching_rules[rule]['antigen_set']

        appointments = randint(11, 12)
        units_per_appointment = randint(3, 4)
        stock = randint(350, 351)
        _excess_supply = 350 - 11 * 3

        warm_up = 7 * 6 * 4
        horizon = 7 * 6 * 5
        cool_down = 0

        # replications = 1500

        if isinstance(anticipation, bool):
            _anticipation = [anticipation and rule == 'Extended'] * 3
        else:
            _anticipation = [antn and rule == 'Extended' for antn in anticipation]

        Antigens.population_abd_usabilities = abd_usability()
        antigens = Antigens(ANTIGENS, rule=matching_antigens, allo_Abs=allo_ab_data.values.flatten())
        antigens.allo_risk = immuno[antigens.antigen_index[3:]].to_numpy().flatten()

        def demand():
            return Demand(antigens, patient_data, appointments, units_per_appointment,
                          antigen_string=False, dummy_data=dummy_data, dummy_extra_demand=_excess_supply)

        def supply():
            return Supply(antigens, donor_data, stock, antigen_string=False)

        def matching():
            return MatchingArea(algo='transport', antigens=antigens, matching_rule=rule, anticipation=_anticipation[0], cost_weights=weights)

        def inventory():
            return Inventory(35, 3_000 - 350)

        pre_compute_folder = pre_compute_folder if _anticipation[1] or _anticipation[2] else None
        manager = SimulationManager(antigens, demand, supply, matching, inventory,
                                    warm_up, horizon, cool_down, replications, seed, pre_compute_folder, _anticipation[1],
                                    _anticipation[2])
        if cpus > 1 and replications > 1:
            manager.do_simulations_parallel(min(cpus, replications))
        else:
            manager.do_simulations()
        manager.statistics()

        pad = [0, 0, 0]
        allo_padded = np.hstack(([pad, pad], np.vstack(manager.allo)))
        short_padded = np.full((2, len(ANTIGENS)), np.array(manager.shorts)[:, None])

        index = ['mismatch_avg', 'mismatch_stderr', 'allo_avg', 'allo_stderr', 'subs_avg', 'subs_stderr', 'short_avg',
                 'short_stderr']
        stacked = np.vstack((*manager.mismatches, allo_padded, *manager.subs, short_padded))
        df = pd.DataFrame(stacked, columns=ANTIGENS, index=index)

        now = datetime.datetime.now()
        folder = os.path.realpath('out/experiments/exp3/' + now.strftime('%Y%m%d'))
        os.makedirs(folder, exist_ok=True)

        file = os.path.join(folder, rule + now.strftime('%H-%M_output.tsv'))

        df.to_csv(file, sep='\t')

        stocks = np.hstack(manager.stocks)
        stock_cols = ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-']
        full_stock_cols = stock_cols + ['_se_' + a for a in stock_cols]
        df2 = pd.DataFrame(stocks, columns=full_stock_cols)

        file2 = os.path.join(folder, rule + now.strftime('%H-%M_stocks.tsv'))

        df2.to_csv(file2, sep='\t')
        
        stocks2 = np.hstack(manager.stocks2)
        stock2_cols = ['O-', 'O+', 'B-', 'B+', 'A-', 'A+', 'AB-', 'AB+', 'R0', 'Fya-', 'Fyb-']
        full_stock2_cols = stock2_cols + ['_se_' + a for a in stock2_cols]
        df22 = pd.DataFrame(stocks2, columns=full_stock2_cols)
        
        file22 = os.path.join(folder, rule + now.strftime('%H-%M_stocks2.tsv'))
        
        df22.to_csv(file22, sep='\t')

        cols = [' to '.join(com) for com in list_of_permutations(
            [('O-', 'O+', 'B-', 'B+', 'A-', 'A+', 'AB-', 'AB+')] * 2)]
        df3 = pd.DataFrame(manager.abo_cm, columns=cols)
        file3 = os.path.join(folder, rule + now.strftime('%H-%M_abocm.tsv'))
        df3.to_csv(file3, sep='\t')

        file4 = os.path.join(folder, rule + now.strftime('%H-%M_failures.json'))

        with open(file4, 'w+') as f4:
            json.dump(manager.failures, f4, indent=2)

        end_time = time.time()
        elapsed_mins = (end_time - start_time) / 60

        print(f'\nThe entire experiment took {elapsed_mins: .1f} minute(s).')

    print(f'\nThe output folder is at {folder}')


def precompute_exp3(rules, anticipation=False, seed=0xBE_BAD_BAE, cpus=1):
    """Pre-computation for Experiment 3

    :param rules:
    :param anticipation:
    :param seed:
    :param cpus:
    :return:
    """
    start_time = time.time()
    start_datetime = datetime.datetime.now().strftime('%Y%m%d-%H-%M')
    print(f'\n###\Pre-comuputing Experiment 3 at {start_datetime} with rules:')
    for rule in rules:
        print(rule)
    print()
    matching_rules = load_rule_sets('BSCSimulator/experiments/matching_rules.json')['MATCHING_RULES']
    donor_data = population_phenotype(ANTIGENS, 0.01, donor=True)
    patient_data = population_phenotype(ANTIGENS, 1.0)
    dummy_data = pad_abd_phenotypes(population_phenotype(ANTIGENS[:3], 0.01), len(ANTIGENS) - 3)
    allo_ab_data = load_alloantibodies()
    data = (donor_data, patient_data)
    immuno = load_immunogenicity()
    folder = os.path.realpath('out/experiments/exp3/precompute/merel/' + start_datetime)
    os.makedirs(folder, exist_ok=True)

    for rule in rules:
        matching_antigens = matching_rules[rule]['antigen_set']

        appointments = randint(11, 12)
        units_per_appointment = randint(3, 4)
        stock = randint(350, 351)
        _excess_supply = 350 - 11 * 3

        warm_up = 7 * 6 * 4
        horizon = 7 * 6 * 5
        cool_down = 0

        replications = 10#5_00#0

        _anticipation = anticipation and rule == 'Extended'

        Antigens.population_abd_usabilities = abd_usability()
        antigens = Antigens(ANTIGENS, rule=matching_antigens, allo_Abs=allo_ab_data.values.flatten())
        antigens.allo_risk = immuno[antigens.antigen_index[3:]].to_numpy().flatten()

        def demand(): return Demand(antigens, patient_data, appointments, units_per_appointment,
                                    antigen_string=False, dummy_data=False, dummy_extra_demand=0)

        def supply(): return Supply(antigens, donor_data, stock, antigen_string=False)

        def matching(): return MatchingArea(algo='transport', antigens=antigens, matching_rule=rule,
                                            anticipation=_anticipation)

        def inventory(): return Inventory(35, 3_000 - 350)

        manager = SimulationManager(antigens, demand, supply, matching, inventory,
                                    warm_up, horizon, cool_down, replications, seed)
        manager.precompute_outfolder = folder
        manager.do_precompute(cpus)
        # manager.serialise_precomputations(folder)

        end_time = time.time()
        elapsed_mins = (end_time - start_time) / 60

        print(f'\nThe precompute took {elapsed_mins: .1f} minute(s).')
        break

    print(f'\nThe output folder is at {folder}')


def creator(constructor, *args, **kwargs):
    """Constructor factory

    :param constructor:
    :param args:
    :param kwargs:
    :return: A function that creates new objects based on 'args' and `kwargs`
    """
    def constructor_func():
        return constructor(*args, **kwargs)

    return constructor_func


def tuning(rule='Extended', seed=0xBE_BAD_BAE, replications=10, cpus=10, weights: np.ndarray = None):
    """Tuning of the simulation parameters
    
    :param str rule: The matching rule to use, defaults to 'Extended'
    :param int seed: The seed to use, defaults to 0xBE_BAD_BAE
    :param int cpus: The number of CPUs to use, defaults to 10
    :return:
    """
    start_datetime = datetime.datetime.now().strftime('%Y%m%d-%H-%M')
    print(f'\n###\Tuning at {start_datetime}')
    matching_rules = load_rule_sets('BSCSimulator/experiments/matching_rules.json')['MATCHING_RULES']
    donor_data = population_phenotype(ANTIGENS, 0.01, donor=True)
    patient_data = population_phenotype(ANTIGENS, 1.0)
    dummy_data = pad_abd_phenotypes(population_phenotype(ANTIGENS[:3], 0.01), len(ANTIGENS) - 3)
    allo_ab_data = load_alloantibodies()
    data = (donor_data, patient_data)
    immuno = load_immunogenicity()
    folder = os.path.realpath('out/experiments/exp3/tuning/')
    os.makedirs(folder, exist_ok=True)

    matching_antigens = matching_rules['Extended']['antigen_set']
    
    if weights is None:
        weights = np.ones(5)

    appointments = randint(33, 34)
    units_per_appointment = randint(10, 11)
    stock = randint(3500, 3501)
    _excess_supply = 3500 - 33 * 10

    warm_up = 7 * 6 * 4
    horizon = 7 * 6 * 5
    cool_down = 0

    # replications = 3

    _anticipation = True

    Antigens.population_abd_usabilities = abd_usability()
    antigens = Antigens(ANTIGENS, rule=matching_antigens, allo_Abs=allo_ab_data.values.flatten())
    antigens.allo_risk = immuno[antigens.antigen_index[3:]].to_numpy().flatten()

    def demand():
        return Demand(antigens, patient_data, appointments, units_per_appointment,
                        antigen_string=False, dummy_data=dummy_data, dummy_extra_demand=_excess_supply)

    def supply():
        return Supply(antigens, donor_data, stock, antigen_string=False)

    def matching():
        return MatchingArea(algo='transport', antigens=antigens, matching_rule=rule, anticipation=_anticipation, cost_weights=weights)

    def inventory():
        return Inventory(35, 30_000 - 3500)

    pre_compute_folder = None
    manager = SimulationManager(antigens, demand, supply, matching, inventory,
                                warm_up, horizon, cool_down, replications, seed, pre_compute_folder, False,
                                False)
    if cpus > 1 and replications > 1:
        manager.do_simulations_parallel(min(cpus, replications))
    else:
        manager.do_simulations()
    manager.statistics()
    
    pad = [0, 0, 0]
    allo_padded = np.hstack(([pad, pad], np.vstack(manager.allo)))
    short_padded = np.full((2, len(ANTIGENS)), np.array(manager.shorts)[:, None])
    
    index = ['mismatch_avg', 'mismatch_stderr', 'allo_avg', 'allo_stderr', 'subs_avg', 'subs_stderr', 'short_avg', 'short_stderr']
    stacked = np.vstack((*manager.mismatches, allo_padded, *manager.subs, short_padded))
    df = pd.DataFrame(stacked, index=index, columns=ANTIGENS)
    
    now = datetime.datetime.now()
    folder = os.path.realpath('out/experiments/exp3/tuning/' + now.strftime('%Y%m%d'))
    os.makedirs(folder, exist_ok=True)

    file = os.path.join(folder, rule + now.strftime('%H-%M_output.tsv'))
    
    df.to_csv(file, sep='\t')
    
    return manager.allo[0]