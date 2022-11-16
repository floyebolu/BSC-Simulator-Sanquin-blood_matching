import os

import numpy as np
import pandas as pd

from BSCSimulator.util import population_phenotype, ANTIGENS


os.chdir('/home/folarin/repos/bsc_simulator/analysis')

xl_file = 'ABO_Rh_groups.xlsx'
aborh_df = pd.read_excel(xl_file, sheet_name=0, skiprows=8)

aborh_df['Rh_CEce_type'] = aborh_df['Rh CEce type'].apply(lambda x: x.split(' '))
aborh_df['Rh_CEce'] = aborh_df['Rh_CEce_type'].apply(lambda x: [1 if y[-1] == '+' else 0 for y in x])
ind = aborh_df['Rh CEce type'] == 'ungrouped'
df = aborh_df.drop(index=list(aborh_df.index[ind]), columns=['Rh CEce type', 'Rh_CEce_type'])

abod_map = {
    'O-': [0, 0, 0],
    'O+': [0, 0, 1],
    'B-': [0, 1, 0],
    'B+': [0, 1, 1],
    'A-': [1, 0, 0],
    'A+': [1, 0, 1],
    'AB-': [1, 1, 0],
    'AB+': [1, 1, 1]}

df['ABORhD'] = df['ABO Rh D group'].apply(lambda x: abod_map[x])
df['ABO Rh group'] = df['ABORhD'] + df['Rh_CEce']

df2 = df[
    ['ABO Rh group', 'Ethnic group (PULSE category code)', 'Whole blood donations collected', 'Donations producing red cell units (standard size)',
     'Donations split to produce neonatal red cell units', 'Donations producing no red cell units',
     'Red cell units produced from these donations which were issued to hospitals for clinical use']]

df2 = df2.rename(columns={'ABO Rh group': 'ABDCEce'})
df2['ABDCcEe'] = df2.ABDCEce.apply(lambda x: x[:4] + [x[5]] + [x[4]] + [x[-1]])

df3 = df2[['ABDCcEe'] + list(df2.columns)[1:-1]]

black_codes = ['N', 'M', 'P']
white_codes = ['A', 'B', 'C', 'T']
asian_codes = ['H', 'J', 'K', 'R', 'L']

grouped_ethnicity = df3.drop(columns=['ABDCcEe']).groupby(['Ethnic group (PULSE category code)'])
black_sums = grouped_ethnicity.sum().loc[black_codes, :].sum()
white_sums = grouped_ethnicity.sum().loc[white_codes, :].sum()

grouped_groups = df3.drop(columns=['Ethnic group (PULSE category code)'])
grouped_groups['ABDCcEe'] = grouped_groups.ABDCcEe.apply(lambda x: tuple(x))
grouped_groups = grouped_groups.groupby(['ABDCcEe'])
group_sums = grouped_groups.sum()
tot_sum = group_sums.sum()

pop_df = population_phenotype(['A', 'B', 'D', 'C', 'c', 'E', 'e'], 0.01, True)

antigen_array = np.array(group_sums.index.to_list())
antigen_df = pd.DataFrame(antigen_array, columns=ANTIGENS[:7])

pows = np.arange(7-1, -1, -1)
ints = 2 ** pows
antints = antigen_array.dot(ints[:, None])

freqs = group_sums / tot_sum

array4 = np.hstack((antints,freqs.iloc[:,4].to_numpy()[:, None]))

groups_df = pd.DataFrame(array4, columns=list(pop_df.columns))
groups_df = groups_df.astype({'phenotype_decimal': 'int32'})

antigen_df.join(groups_df).to_csv('ABDCcEe_donor_frequencies.tsv', sep='\t', index=False)

is_black_codes = df3['Ethnic group (PULSE category code)'].isin(black_codes)
is_white_codes = df3['Ethnic group (PULSE category code)'].isin(white_codes)
black_groups = df3.loc[is_black_codes, :]
white_groups = df3.loc[is_white_codes, :]

black_groups = black_groups.drop(columns=['Ethnic group (PULSE category code)'])
black_antigen_array = np.array(black_groups.ABDCcEe.to_list())
black_antigen_df = pd.DataFrame(black_antigen_array, columns=ANTIGENS[:7])
white_groups = white_groups.drop(columns=['Ethnic group (PULSE category code)'])
white_antigen_array = np.array(white_groups.ABDCcEe.to_list())
white_antigen_df = pd.DataFrame(white_antigen_array, columns=ANTIGENS[:7])

black_antints = black_antigen_array.dot(ints[:, None])
white_antints = white_antigen_array.dot(ints[:, None])
black_freqs = black_groups.drop(columns=['ABDCcEe']) /black_groups.drop(columns=['ABDCcEe']).sum()
white_freqs = white_groups.drop(columns=['ABDCcEe']) /white_groups.drop(columns=['ABDCcEe']).sum()

df_cols = ['phenotype_decimal', 'frequencies']
temp_arr = np.hstack((black_antints, black_freqs.iloc[:,4].to_numpy()[:, None]))
black_df = pd.DataFrame(temp_arr, columns=df_cols)
black_df = black_df.astype({'phenotype_decimal': 'int32'})
temp_arr = np.hstack((white_antints, white_freqs.iloc[:,4].to_numpy()[:, None]))
white_df = pd.DataFrame(temp_arr, columns=df_cols)
white_df = white_df.astype({'phenotype_decimal': 'int32'})

black_antigen_df.join(black_df).to_csv('ABDCcEe_blackdonor_frequencies.tsv', sep='\t', index=False)
white_antigen_df.join(white_df).to_csv('ABDCcEe_whitedonor_frequencies.tsv', sep='\t', index=False)
