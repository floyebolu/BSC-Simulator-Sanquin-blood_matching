import numpy as np


ANTIGENS = ["A", "B", "D", "C", "c", "E", "e", "K", "k", "Fya", "Fyb", "Jka", "Jkb", "M", "N", "S", "s"]


def antigen_distribution(donor=False):
    #               A  B  Whi    Bla
    AB = np.array([[0, 0, 0.440, 0.490],
                   [1, 0, 0.430, 0.200],
                   [0, 1, 0.090, 0.270],
                   [1, 1, 0.040, 0.040]])

    #                   A  B  Whi    Bla
    AB_don = np.array([[0, 0, 0.535, 0.535],
                       [1, 0, 0.350, 0.170],
                       [0, 1, 0.091, 0.271],
                       [1, 1, 0.024, 0.024]])

    #               D  C  c  E  e  Whi   Bla
    Rh = np.array([[0, 1, 0, 1, 0, 0.000, 0.000],  # D- c- e-
                   [1, 1, 0, 1, 0, 0.000, 0.000],  # c- e-
                   [0, 0, 1, 1, 0, 0.000, 0.000],  # D- C- e-
                   [1, 0, 1, 1, 0, 0.023, 0.002],  # C- e-
                   [0, 1, 1, 1, 0, 0.000, 0.000],  # D- e-
                   [1, 1, 1, 1, 0, 0.001, 0.000],  # e-
                   [0, 1, 0, 0, 1, 0.000, 0.000],  # D- c- E-
                   [1, 1, 0, 0, 1, 0.185, 0.020],  # c- E-
                   [0, 0, 1, 0, 1, 0.151, 0.068],  # D- C- E-
                   [1, 0, 1, 0, 1, 0.021, 0.458],  # C- E-
                   [0, 1, 1, 0, 1, 0.008, 0.005],  # D- E-
                   [1, 1, 1, 0, 1, 0.349, 0.210],  # E-
                   [0, 1, 0, 1, 1, 0.000, 0.000],  # D- c-
                   [1, 1, 0, 1, 1, 0.002, 0.000],  # c-
                   [0, 0, 1, 1, 1, 0.009, 0.000],  # D- C-
                   [1, 0, 1, 1, 1, 0.118, 0.186],  # C-
                   [0, 1, 1, 1, 1, 0.000, 0.000],  # D-
                   [1, 1, 1, 1, 1, 0.133, 0.040]])
    Rh[:, 5:] = Rh[:, 5:] / np.sum(Rh[:, 5:], 0)

    #                    D  C  c  E  e  Whi    Bla
    Rh_don =  np.array([[0, 1, 0, 1, 0, 0.000, 0.000],  # D- c- e-
                        [1, 1, 0, 1, 0, 0.000, 0.000],  # c- e-
                        [0, 0, 1, 1, 0, 0.000, 0.000],  # D- C- e-
                        [1, 0, 1, 1, 0, 0.021, 0.002],  # C- e-
                        [0, 1, 1, 1, 0, 0.000, 0.000],  # D- e-
                        [1, 1, 1, 1, 0, 0.001, 0.000],  # e-
                        [0, 1, 0, 0, 1, 0.000, 0.000],  # D- c- E-
                        [1, 1, 0, 0, 1, 0.167, 0.018],  # c- E-
                        [0, 0, 1, 0, 1, 0.225, 0.144],  # D- C- E-
                        [1, 0, 1, 0, 1, 0.019, 0.417],  # C- E-
                        [0, 1, 1, 0, 1, 0.012, 0.012],  # D- E-
                        [1, 1, 1, 0, 1, 0.314, 0.191],  # E-
                        [0, 1, 0, 1, 1, 0.000, 0.000],  # D- c-
                        [1, 1, 0, 1, 1, 0.002, 0.000],  # c-
                        [0, 0, 1, 1, 1, 0.013, 0.000],  # D- C-
                        [1, 0, 1, 1, 1, 0.106, 0.169],  # C-
                        [0, 1, 1, 1, 1, 0.000, 0.000],  # D-
                        [1, 1, 1, 1, 1, 0.120, 0.036]])
    Rh_don[:, 5:] = Rh_don[:, 5:] / np.sum(Rh_don[:, 5:], 0)

    #              K  k  Whi    Bla
    K = np.array([[0, 0, 0.000, 0.000],
                  [1, 0, 0.002, 0.000],
                  [0, 1, 0.910, 0.980],
                  [1, 1, 0.088, 0.020]])

    #               Fya Fyb Whi    Bla
    Fy = np.array([[0,  0,  0.000, 0.680],
                   [1,  0,  0.170, 0.090],
                   [0,  1,  0.340, 0.220],
                   [1,  1,  0.490, 0.010]])

    #               Jka Jkb Whi    Bla
    Jk = np.array([[0,  0,  0.000, 0.000],
                   [1,  0,  0.263, 0.511],
                   [0,  1,  0.234, 0.081],
                   [1,  1,  0.503, 0.408]])

    #                M   N   S   s  Whi    Bla
    MNS = np.array([[1,  0,  0,  0, 0.000, 0.004],
                    [0,  1,  0,  0, 0.000, 0.007],
                    [1,  1,  0,  0, 0.000, 0.004],
                    [1,  0,  1,  0, 0.060, 0.020],
                    [0,  1,  1,  0, 0.010, 0.020],
                    [1,  1,  1,  0, 0.040, 0.020],
                    [1,  0,  0,  1, 0.080, 0.160],
                    [0,  1,  0,  1, 0.150, 0.190],
                    [1,  1,  0,  1, 0.220, 0.325],
                    [1,  0,  1,  1, 0.140, 0.070],
                    [0,  1,  1,  1, 0.060, 0.050],
                    [1,  1,  1,  1, 0.240, 0.130]])

    antigens = [AB, Rh, K, Fy, Jk, MNS]
    if donor:
        antigens = [AB_don, Rh_don, K, Fy, Jk, MNS]
    #       for i in range(0,len(antigens)):
    #           antigens[i][:,-2:-1] = np.dot(antigens[i][:,-2:], self.pop_dist)
    #           antigens[i] = np.delete(antigens[i],-1, axis=1)
    return antigens


def bloodgroup_frequency(antigens_incl, pop_dist, donor=False):
    antigens = antigen_distribution(donor=donor)
    bg_systems = np.array([0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 5])
    systems_incl = np.unique(bg_systems[antigens_incl])

    phens = np.array([])
    freq = np.array([])

    for k in systems_incl:
        mat = antigens[k][:, np.append(antigens_incl[sum(bg_systems < k):sum(bg_systems < k + 1)], [True, True])]
        unique_rows = np.unique(mat[:, :-2], axis=0)
        freq_vec = np.zeros([np.size(unique_rows, 0), 2])

        # exclude bloodgroups that do not occur (occur with frequency 0)
        excl_vec = [True] * len(unique_rows)
        for l in range(len(unique_rows)):
            log_vec = np.all(mat[:, :-2] == unique_rows[l, :], axis=1)
            freq_vec[l, :] = sum(mat[log_vec, -2:])
            if sum(freq_vec[l, :]) == 0:
                excl_vec[l] = False

        unique_rows = unique_rows[excl_vec]
        freq_vec = freq_vec[excl_vec]

        if np.size(phens, 0) == 0:
            phens = unique_rows
            freq = freq_vec
        else:
            phens = np.concatenate((np.kron(phens, np.ones([np.size(unique_rows, 0), 1])), np.kron(
                np.ones([np.size(phens, 0), 1]), unique_rows)), axis=1)
            freq = np.kron(freq, np.ones([np.size(freq_vec, 0), 1])) * np.kron(np.ones([np.size(freq, 0), 1]), freq_vec)

    return phens, freq.dot(pop_dist)


if __name__ == '__main__':
    #                         A   B   D   C   c   E   e   K   k   Fya Fyb Jka Jkb M   N   S   s
    antigens_incl = np.array([1,  1,  1,  1,  1,  1,  1,  1,  0,  1,  1,  1,  1,  0,  0,  1,  1]) > 0
    pop_dist = np.array([[1.0], [0.0]])

    antigens = antigen_distribution()
    phens, freq_phens = bloodgroup_frequency(antigens_incl, pop_dist)
