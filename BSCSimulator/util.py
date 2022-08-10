import os

import numpy as np
import pandas as pd

from BSCSimulator.bloodgroups import ANTIGENS, bloodgroup_frequency


def create_pop_phenotype_table(output_file):
    phen, freq_whi = bloodgroup_frequency(np.full(17, True), np.array([[1], [0]]))
    _, freq_bla = bloodgroup_frequency(np.full(17, True), np.array([[0], [1]]))
    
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


def population_phenotype(antigens, black_pop_ratio):
    ant_to_include = np.array([ant in antigens for ant in ANTIGENS])
    pop_ratio = np.array([[1-black_pop_ratio], [black_pop_ratio]])

    phen, freq_pop = bloodgroup_frequency(ant_to_include, pop_ratio)

    antigens = np.array(ANTIGENS)[ant_to_include]

    pows = np.arange(len(antigens) - 1, -1, -1)
    ints = 2 ** pows
    antints = phen.dot(ints[:, None])
    df = pd.DataFrame(antints, columns=['phenotype_decimal']).astype(int)
    df['frequencies'] = freq_pop
    return df
