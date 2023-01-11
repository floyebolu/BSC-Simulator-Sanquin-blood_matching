import numexpr as ne
import numpy as np


def usability(supply, demand):
    assert len(demand.shape) == 2
    usability_norm = demand.size
    supply = np.atleast_2d(supply)
    demand_3d = demand[:, :, None]
    demand_rotated = np.swapaxes(demand_3d, 1, 2)
    usability = np.sum(demand_rotated >= supply, axis=(0, 2)) / usability_norm
    return usability


def phenotype_usability(supply, demand):
    assert len(demand.shape) == 2
    usability_norm = len(demand)
    supply = np.atleast_2d(supply)
    demand_3d = demand[:, :, None]
    demand_rotated = np.swapaxes(demand_3d, 1, 2)
    usability = np.all(demand_rotated >= supply, axis=2).sum(axis=0) / usability_norm
    return usability


def pop_phenotype_usability(abd_phenotypes, frequencies):
    usability = frequencies[abd_phenotypes.flatten()]
    return usability


def receivability(supply, demand):
    assert len(supply.shape) == 2
    receivability_norm = supply.size
    demand = np.atleast_2d(demand)
    supply_3d = supply[:, :, None]
    supply_rotated = np.swapaxes(supply_3d, 1, 2)
    receivability = np.sum(supply_rotated <= demand, axis=(0, 2)) / receivability_norm
    return receivability


def sum_of_substitutions(supply, demand, weights=None):
    assert len(demand.shape) == 2
    weights = np.ones(demand.shape[1]) if weights is None else weights
    substitution_norm = weights.sum()
    supply = np.atleast_2d(supply)
    demand_3d = demand[:, :, None]
    demand_rotated = np.swapaxes(demand_3d, 1, 2)
    substitutions = ne.evaluate('sum((demand_rotated > supply) * weights, axis=2)') / substitution_norm
    return substitutions


def immunogenicity(supply, demand, risk):
    assert len(demand.shape) == 2
    risk_norm = risk.sum()
    supply = np.atleast_2d(supply)
    demand_3d = demand[:, :, None]
    demand_rotated = np.swapaxes(demand_3d, 1, 2)
    immunogenicity = ne.evaluate('sum((demand_rotated < supply) * risk, axis=2)') / risk_norm
    return immunogenicity


def opportunity_cost(supply, demand, normalised=True):
    Fsi = usability(supply, demand)
    Fsj = usability(demand, demand)
    Fsj = Fsj[:, None]
    oc = Fsi - Fsj
    if normalised:
        oc = oc / Fsi
    return oc


def major_antigen_substitution(supply, demand, population=False, pop_frequencies=None):
    if population:
        Fsi = pop_phenotype_usability(supply, pop_frequencies)
        Fsj = pop_phenotype_usability(demand, pop_frequencies)
    else:
        Fsi = phenotype_usability(supply, demand)
        Fsj = phenotype_usability(demand, demand)
    Fsj = Fsj[:, None]
    mas = Fsi - Fsj
    return mas


def fifo_discount(remaining_shelf_life, max_life=35, reqs_dates=None, scd_pat=False):
    if reqs_dates is None:
        discount = _fifo_discount(remaining_shelf_life)
        # Penalise forecasted units so they cannot be used for today's requests
        discount[remaining_shelf_life > max_life] = -1e17
        discount = discount[None, :]
        if np.any(scd_pat):
            len_demand = len(scd_pat)
            discount = np.full((len_demand, discount.size), discount)
            discount[scd_pat] = 0
    else:
        _remaining_shelf_life = remaining_shelf_life[None, :] - reqs_dates[:, None]
        discount = _fifo_discount(_remaining_shelf_life)
        allocating_to_the_past = (remaining_shelf_life - max_life)[None, :] > reqs_dates[:, None]
        will_expire = _remaining_shelf_life < 0
        # discount[_shelf_life > max_life] = -1e17
        discount[allocating_to_the_past] = -1e24
        discount[will_expire] = -1e10
        if np.any(scd_pat):
            discount[scd_pat] = 0
    return discount


def young_blood_penalty(unit_age, max_young_blood=14, scd_pat=True, reqs_dates=None):
    if reqs_dates is None:
        penalty = _young_blood_penalty(unit_age)
        # Penalise non-young blood so it cannot be used
        penalty[unit_age > max_young_blood] = 1e17
        penalty = penalty[None, :]
        if not np.all(scd_pat):
            len_demand = len(scd_pat)
            penalty = np.full((len_demand, penalty.size), penalty)
            penalty[~scd_pat] = 0
    else:
        _unit_age = unit_age[None, :] + reqs_dates[:, None]
        penalty = _young_blood_penalty(_unit_age)
        allocating_to_the_past = _unit_age < 0
        penalty[allocating_to_the_past] = 1e24
        will_be_old_blood = _unit_age > max_young_blood
        penalty[will_be_old_blood] = 1e17
        if not np.all(scd_pat):
            penalty[~scd_pat] = 0
    return penalty


def _fifo_discount(shelf_life):
    discount = ne.evaluate('0.5 ** (shelf_life / 5)')
    return discount


def _young_blood_penalty(unit_age, a=7.686455, b=9.580724, c=0, d=1.1976):
    penalty = (-1/a * unit_age + np.exp(unit_age - b) + c) * d
    # penalty = ne.evaluate('(-1/a * shelf_life + exp(shelf_life - b) + c) * d')
    return penalty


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

    S = sum_of_substitutions(supply, demand)
    print(f'\nSubstitutions normalised:\n{S}')

    Imm = immunogenicity(supply, demand, np.array([2, 1, 5, 8]))
    print(f'\nImmunogenicity normalised:\n{Imm[:4, :4]}')

    Fsj = usability(demand, demand)
    print(f'\nUsability of demanded units:\n{Fsj}')

    Fsj_ex = Fsj[:, None]
    OC = (Fs - Fsj_ex) / Fs
    OC[OC < 0] = 10
    print(f'\nOpportunity Cost:\n{OC}')

    C = OC + Imm + S
    print(f'\nCost Matrix:\n{C}')
