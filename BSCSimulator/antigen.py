from typing import List, Union

import numpy as np


def binarray(a: int, w: int = 8):
    b = [int(i) for i in f'{a:0{w}b}']
    return np.array(b)


def count_set_bits(n: int):
    count = 0
    while (n):
        n &= (n-1)
        count += 1
    return count


def bnot(a: int, m: int = 0):
    if m == 0:
        m = 2 ** a.bit_length() - 1
    return ~a & m


def counts_to_cumulative(counts: np.ndarray):
    mask = counts > 0
    non_zero_counts = counts[mask]
    return np.cumsum(non_zero_counts, dtype=np.int32)


def get_set_bits_indexes(a: np.ndarray, cum_counts: Union[List[int], np.ndarray]):
    a = a == 1
    antigens = np.array([np.arange(a.shape[1]) for _ in range(a.shape[0])])
    unpartitioned_antigens = antigens[a]
    partitioned_antigens = np.split(unpartitioned_antigens, cum_counts)
    return partitioned_antigens
