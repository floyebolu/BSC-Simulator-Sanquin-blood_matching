import os

import numpy as np
import pandas as pd

from BSCSimulator.bloodgroups import bloodgroup_frequency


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
