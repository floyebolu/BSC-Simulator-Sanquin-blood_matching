import numpy as np


def usability(supply, demand):
    assert len(demand.shape) == 2
    usability_norm = demand.size
    supply = np.atleast_2d(supply)
    num_supply = supply.shape[0]
    demand_3d = np.dstack([demand for j in range(num_supply)])
    demand_rotated = np.swapaxes(demand_3d, 1, 2)
    usability = np.sum(demand_rotated >= supply, axis=(0, 2)) / usability_norm
    return usability


def receivability(supply, demand):
    assert len(supply.shape) == 2
    receivability_norm = supply.size
    demand = np.atleast_2d(demand)
    num_demand = demand.shape[0]
    supply_3d = np.dstack([supply for j in range(num_demand)])
    supply_rotated = np.swapaxes(supply_3d, 1, 2)
    receivability = np.sum(supply_rotated <= demand, axis=(0, 2)) / receivability_norm
    return receivability


if __name__ == "__main__":
    np.random.seed(20220228)
    extreme_phens = np.array([[1, 1, 1, 1], [0, 0, 0, 0]])
    supply = np.vstack((extreme_phens, np.random.randint(0, 2, (13, 4))))
    demand = np.vstack((extreme_phens, np.random.randint(0, 2, (5, 4))))
    print('Supply:\n', supply)
    print('Demand:\n', demand)
    print()

    F_1 = usability(supply[0], demand)
    print(f'Usability of first supply unit: {F_1[0]}.\n')

    F_2 = usability(supply[1], demand)
    print(f'Usability of second supply unit: {F_2[0]}.\n')

    F_last = usability(supply[-1], demand)
    print(f'Usability of last supply unit: {F_last[0]}.\n')

    Fs = usability(supply, demand)
    print(f'\nUsability:\n{Fs}')

    Fd = receivability(supply, demand)
    print(f'\nReceivability:\n{Fd}')
