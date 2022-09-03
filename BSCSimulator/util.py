import os

import numpy as np
import pandas as pd

from BSCSimulator.bloodgroups import ANTIGENS, bloodgroup_frequency


def create_pop_phenotype_table(output_file, donor=False):
    phen, freq_whi = bloodgroup_frequency(np.full(17, True), np.array([[1], [0]]), donor=donor)
    _, freq_bla = bloodgroup_frequency(np.full(17, True), np.array([[0], [1]]), donor=donor)

    antigens = ["A", "B", "D", "C", "c", "E", "e", "K", "k", "Fya", "Fyb", "Jka", "Jkb", "M", "N", "S", "s"]

    df = pd.DataFrame(phen, columns=antigens)
    df['Black_frequencies'] = freq_bla
    df['White_frequencies'] = freq_whi

    pows = np.arange(len(antigens) - 1, -1, -1)
    ints = 2 ** pows
    antints = phen.dot(ints[:, None])

    df['Phenotype_decimal'] = antints
    df2 = df[antigens + ['Phenotype_decimal']].copy()
    df2 = df2.astype(int)

    df2['Black_frequencies'] = freq_bla
    df2['White_frequencies'] = freq_whi

    freq_file = os.path.realpath(output_file)
    df2.to_csv(freq_file, sep='\t', index=False)
    return df2


def population_phenotype(antigens, black_pop_ratio, donor=False):
    ant_to_include = np.array([ant in antigens for ant in ANTIGENS])
    pop_ratio = np.array([[1 - black_pop_ratio], [black_pop_ratio]])

    phen, freq_pop = bloodgroup_frequency(ant_to_include, pop_ratio, donor=donor)

    antigens = np.array(ANTIGENS)[ant_to_include]

    pows = np.arange(len(antigens) - 1, -1, -1)
    ints = 2 ** pows
    antints = phen.dot(ints[:, None])
    df = pd.DataFrame(antints, columns=['phenotype_decimal']).astype(int)
    df['frequencies'] = freq_pop
    return df


def pad_abd_phenotypes(df, padding_length):
    df.phenotype_decimal *= 2 ** padding_length
    df.phenotype_decimal += 2 ** padding_length - 1
    return df


def abd_usability():
    pop_phens = population_phenotype(ANTIGENS[:3], 0.01, donor=True)
    antints = pop_phens.phenotype_decimal.to_numpy().flatten()
    phen_freqs = pop_phens.frequencies.to_numpy().flatten()
    compatibility = [   [True] * 8,
                        [False, True] * 4,
                        [False, False, True, True] * 2,
                        [False, False, False, True] * 2,
                        [False] * 4 + [True] * 4,
                        [False] * 4 + [False, True] * 2,
                        [False] * 6 + [True] * 2,
                        [False] * 6 + [False, True]
                    ]
    usability = [phen_freqs[compatibility[i]].sum() for i in range(8)]
    return np.array(usability)


def list_of_permutations(domain_list) -> list:
    prototype = []
    num_permutations = 1
    divisors = []
    len_dl = len(domain_list)
    for i in range(len_dl - 1, -1, -1):
        domain = domain_list[i]
        prototype = prototype + [domain[0]]
        len_d = len(domain)
        num_permutations = num_permutations * len_d
        divisors.append(num_permutations / len_d)
    permutation_list = []
    for i in range(num_permutations):
        permutation = []
        for j in range(len_dl):
            domain = domain_list[j]
            k = int(i / divisors[(len_dl - 1 - j)]) % len(domain)
            permutation.append(domain[k])
        permutation_list.append(permutation)
    return permutation_list