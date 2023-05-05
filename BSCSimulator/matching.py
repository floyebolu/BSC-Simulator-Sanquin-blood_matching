"""Classes for matching platform/area and algorithms."""

import numpy as np
import ot
import gurobipy as gp

from .antigen import Antigens, bnot, not_compatible
from .metrics import fifo_discount, immunogenicity, major_antigen_substitution, sum_of_substitutions, young_blood_penalty


class MatchingArea:

    def __init__(self, algo=None, antigens: Antigens = None, matching_rule='ABOD', anticipation=False, cost_weights=None) -> None:
        self.current_date = 0
        self.matches = np.empty((0, 5), dtype=int)  # ID demand, supply, date, type demand, supply
        self.pending_requests = np.empty(shape=(0, 5), dtype=int)  # 5th column = matched or not
        self.copy_of_inventory = None
        self.matching_algo = algo
        self.matching_rule = matching_rule
        self.antigens = antigens
        self._todays_matches = None
        self.matches_costs = None
        self.immediately_unmet_requests = np.empty(shape=(0, 6), dtype=int)
        self.num_matches = 0
        self.abo_cm_combos = None
        self.abo_cm_counts = 0
        self.scd_shortages = 0
        self.pr_allo_abs = np.empty(shape=(0, len(self.antigens.alloantibody_freqs)), dtype=bool)
        self.anticipation = anticipation
        self.forecast_units = np.empty(shape=(0, 3), dtype=int)
        self.forecast_requests = np.empty(shape=(0, 5), dtype=int)  # 5th column = matched or not
        self.fr_allo_abs = np.empty(shape=(0, len(self.antigens.alloantibody_freqs)), dtype=bool)
        if cost_weights is None:
            cost_weights = np.array([1, 1, 1, 1, 1])
        elif np.abs(cost_weights).sum() == 0:
            cost_weights = np.array([1, 1, 1, 1, 1])
        _cost_weights = cost_weights / np.abs(cost_weights).sum()
        _cost_weights[2] = _cost_weights[1] # Equal weight for major antigen substitution and sum of substitutions
        self.transport_matching_weights = _cost_weights

    def tick(self):
        self.current_date += 1

    # TODO: Accumulate costs to requests that were not satisfied
    def track_unmatched_requests(self):
        if self.pending_requests.size == 0:
            return
        time = np.full(len(self.pending_requests), self.current_date)[:, None]
        unmet_requests = np.hstack((self.pending_requests, time))
        self.immediately_unmet_requests = np.vstack((self.immediately_unmet_requests, unmet_requests))

    def remove_matched_requests(self):
        # TODO: Parameterize whether partially satisfied requests are removed.
        # Currently they are removed if at least a unit of blood supplied
        i = self.pending_requests[:, 4] < 0
        self.pending_requests = self.pending_requests[i]
        self.pr_allo_abs = self.pr_allo_abs[i]

    def get_inventory(self, inventory):
        store = inventory.store.copy()
        self.copy_of_inventory = store

    def receive_new_requests(self, demand, abs_mask=None):
        demand = np.atleast_2d(demand)
        if demand.size <= 0:
            return
        if demand.shape[1] < self.pending_requests.shape[1]:
            padding_shape = (demand.shape[0], self.pending_requests.shape[1] - demand.shape[1])
            padding = np.zeros(padding_shape, dtype=int)
            demand = np.hstack((demand, padding))
        self.pending_requests = np.vstack((self.pending_requests, demand))
        if abs_mask is None:
            abs_mask = np.full((len(demand), self.pr_allo_abs.shape[1]), False)
        self.pr_allo_abs = np.vstack((self.pr_allo_abs, abs_mask))

    def get_forecasts(self, units, requests):
        self.forecast_units = units.copy()
        # TODO: This needs to be handled in a better way
        padding_shape = (requests[0].shape[0], 1)
        padding = np.zeros(padding_shape, dtype=int)
        self.forecast_requests = np.hstack((requests[0], padding))
        self.fr_allo_abs = requests[1].copy()

    def matching_algorithm(self):
        if self.matching_algo is None or self.matching_algo == 'default':
            return self.default_matching()
        elif self.matching_algo == 'transport':
            return self.transport_matching()

    def default_matching(self):
        matches = []
        free_inventory = np.full(len(self.copy_of_inventory), True)
        inv_index = np.arange(len(free_inventory))
        for i, request in enumerate(self.pending_requests):
            antigen_compatibility = bnot(request[1], self.antigens.mask) & self.copy_of_inventory[:, 1]
            compatibility = antigen_compatibility < 2 ** (self.antigens.vector_length - 3)  # Minus 3 for ABD antigens
            avail_and_compat = compatibility & free_inventory
            if not avail_and_compat.any():
                continue
            num_matched_units = avail_and_compat.sum()
            self.pending_requests[i, 4] = num_matched_units
            ind = inv_index[avail_and_compat][:num_matched_units]
            matched_units = self.copy_of_inventory[avail_and_compat][:num_matched_units]
            free_inventory[ind] = False
            matches.extend(
                [[request[0], matched_unit[0], self.current_date, request[1], matched_unit[1]] for matched_unit in
                 matched_units])
        self._todays_matches = np.array(matches)
        return matches

    # @jit(nopython=False)
    def transport_matching(self, shelf_life=35, max_young_blood=14, solver='POT'):
        matches = []
        if self.pending_requests.size == 0:
            self._todays_matches = np.array(matches)
            return matches

        reqs = self.pending_requests
        reqs_ab_mask = self.pr_allo_abs
        units = self.copy_of_inventory
        num_f_units = 0
        if self.anticipation and self.forecast_units.size > 0:
            units = np.vstack((units, self.forecast_units))
            num_f_units = len(self.forecast_units)
        num_f_reqs = 0
        if self.anticipation and self.forecast_requests.size > 0:
            reqs = np.vstack((reqs, self.forecast_requests))
            reqs_ab_mask = np.vstack((reqs_ab_mask, self.fr_allo_abs))
            num_f_reqs = len(self.forecast_requests)
        reqs_phen = self.antigens.convert_to_binarray(reqs[:, 1])
        units_phen = self.antigens.convert_to_binarray(units[:, 1])
        num_units = len(units_phen)
        num_reqs = len(reqs_phen)
        units_hist = np.ones(num_units, np.int64)
        reqs_hist = reqs[:, 2].astype(np.int64)
        sum_reqs = reqs_hist.sum()
        # Alloantibodies
        reqs_abs = np.ones((reqs_phen.shape[0], reqs_phen.shape[1] - 3), dtype=int)
        abs_idx = (reqs_phen[:, 3:] == 0) & reqs_ab_mask
        reqs_abs[abs_idx] = 0
        if self.matching_rule == 'ABOD':
            reqs_abo_abs_phens = np.hstack((reqs_phen[:, :3], reqs_abs))
        else:
            reqs_abo_abs_phens = np.hstack((reqs_phen[:, :8], reqs_abs[:, 5:]))
        reqs_abo_abs = self.antigens.binarray_to_int(reqs_abo_abs_phens)

        # ABOD stock levels over time horizon
        self._measure_stock_levels(units_phen[:num_units - num_f_units, :3])
        ant2watch = [114688, 114688, 114688, 114688, 114688, 114688, 114688, 114688, 31744, 128, 64]
        phen2watch = [0, 16384, 32768, 49152, 65536, 81920, 98304, 114688, 21504, 0, 0]
        ant2watch = np.array(ant2watch)
        phen2watch = np.array(phen2watch)
        self._measure_stock_levels2(units[:, 1], ant2watch, phen2watch)

        # Calculate components of cost function
        scd_patients = reqs[:, 0] >= 0
        major = self.antigens.major_mask
        minor = self.antigens.minor_mask
        if self.matching_rule != 'ABOD':
            non_rh_kell_allo_normalised = self.antigens.allo_risk[minor[3:]]
            non_rh_kell_allo_normalised[:5] = 0
            imm = immunogenicity(units_phen[:, minor], reqs_phen[:, minor], non_rh_kell_allo_normalised)
            subst = sum_of_substitutions(units_phen[:, minor], reqs_phen[:, minor], self.antigens.allo_risk[minor[3:]])
        if self.anticipation:
            units_abod_ints = units[:, 1] >> self.antigens.vector_length - 3
            reqs_abod_ints = reqs[:, 1] >> self.antigens.vector_length - 3
            usab_diff = major_antigen_substitution(units_abod_ints, reqs_abod_ints, self.anticipation,
                                                   self.antigens.population_abd_usabilities)
            fifo = fifo_discount(shelf_life + units[:, 2] - self.current_date, shelf_life,
                                 reqs[:, 3] - self.current_date, scd_patients)
            old_blood = young_blood_penalty(self.current_date - units[:, 2], max_young_blood,
                                            reqs[:, 3] - self.current_date, scd_patients)
        else:
            usab_diff = major_antigen_substitution(units_phen[:, major], reqs_phen[:, major])
            fifo = fifo_discount(shelf_life + units[:, 2] - self.current_date, scd_pat=scd_patients)
            old_blood = young_blood_penalty(self.current_date - units[:, 2], scd_pat=scd_patients)
        antigen_compatibility = not_compatible(reqs_abo_abs, units[:, 1][None, :], self.antigens.mask)
        abod_incompat_indices = antigen_compatibility > 0
        incompat_indices = usab_diff < 0
        usab_diff[incompat_indices] = 0
        abod_incompat = np.zeros(usab_diff.shape)
        abod_incompat[abod_incompat_indices] = 1e32
        
        core_fifo = np.abs(fifo) <= 1        
        w = self.transport_matching_weights
        w_3 = w[3] * core_fifo
        w_3[w_3 == 0] = 1
        core_old_blood = old_blood <= young_blood_penalty(np.array([max_young_blood]), max_young_blood)[0,0]
        w_4 = w[4] * core_old_blood
        w_4[w_4 == 0] = 1

        if self.matching_rule != 'ABOD':
            cost_matrix = w[0] * imm + w[2] * subst + w[1] * usab_diff + abod_incompat - w_3 * fifo + w_4 * old_blood
        else:
            cost_matrix = usab_diff + abod_incompat - fifo + old_blood

        # If there are no abod compatible units, a request is given something.
        # Need to force matcher to give a dummy unit in that case.
        # Do this by adding dummy units even when supply > demand
        # Let's say a buffer of 101% of demand
        buff = int(np.ceil(sum_reqs * 1.01))
        dummy_units = np.full(num_reqs, 1e16)
        cost_matrix = np.hstack((cost_matrix, dummy_units[:, None]))
        units_hist = np.append(units_hist, buff)
        sum_units = num_units + buff
        if sum_reqs > sum_units:
            dummy_units = np.full(num_reqs, 1e16)
            cost_matrix = np.hstack((cost_matrix, dummy_units[:, None]))
            units_hist = np.append(units_hist, sum_reqs - sum_units)
        elif sum_units > sum_reqs:
            dummy_reqs = np.full(num_units + 1, 0)
            cost_matrix = np.vstack((cost_matrix, dummy_reqs))
            reqs_hist = np.append(reqs_hist, sum_units - sum_reqs)
        num_t_units = num_units - num_f_units
        num_t_reqs = num_reqs - num_f_reqs

        num_iters = [10_000_000, 20_000_000, 50_000_000, 150_000_000]
        attempts = len(num_iters)
        for att, itern in enumerate(num_iters):
            try:
                if solver == 'POT':
                    plan = ot.emd(units_hist, reqs_hist, cost_matrix.T, numItermax=itern)
                    _plan = plan[:num_t_units, :num_t_reqs].T
                    assert not np.any(_plan[abod_incompat_indices[:num_t_reqs, :num_t_units]] > 0)
                    break
                elif solver == 'GUROBI':
                    model = gp.Model('transport')
                    model.Params.LogToConsole = 0
                    t_plan = model.addMVar(cost_matrix.T.shape, lb=0, vtype=gp.GRB.INTEGER, name='transport_plan')
                    pre_one = np.ones(cost_matrix.T.shape[0])
                    post_one = np.ones(cost_matrix.T.shape[1])[:, None]
                    model.setObjective(np.kron(pre_one, post_one.T) @ (t_plan.reshape(-1) * cost_matrix.T.reshape(-1)), gp.GRB.MINIMIZE)
                    model.addConstr(t_plan @ post_one == units_hist[:, None])
                    model.addConstr(pre_one @ t_plan == reqs_hist)
                    model.optimize()
                    plan = t_plan.X
                    _plan = plan[:num_t_units, :num_t_reqs].T
                    assert not np.any(_plan[abod_incompat_indices[:num_t_reqs, :num_t_units]] > 0)
                    break
            except AssertionError as e:
                if att + 1 < attempts:
                    continue
                else:
                    raise RuntimeError('Transport solver did not find optimum.') from e

        # _plan = plan[:num_units, :num_reqs].T
        i = np.arange(_plan.size).reshape(_plan.shape)
        i_match = i[_plan > 0]
        di = i_match % num_t_units
        pj = i_match // num_t_units

        times = np.full(len(di), self.current_date, np.int64)[:, None]
        reqs[:num_t_reqs, 4] = _plan.sum(axis=1)
        matches = np.hstack((reqs[pj, 0:1], units[di, 0:1], times, reqs[pj, 1:2], units[di, 1:2]))
        self._todays_matches = matches

        # Measure crossmatching
        self._measure_abod_crossmatch(di, pj, units_phen, reqs_phen)

        return matches

    def update_matches(self, remove_dummy_demand=True):
        if self._todays_matches.size > 0:
            _todays_matches = self._todays_matches
            if remove_dummy_demand:
                _todays_matches = self._todays_matches[self._todays_matches[:, 0] >= 0]
            self.matches = np.vstack((self.matches, _todays_matches))
            self.num_matches += len(_todays_matches)
            self.scd_shortages += self.pending_requests[self.pending_requests[:, 0] >= 0, 2].sum() - len(_todays_matches)
        else:
            self.scd_shortages += self.pending_requests[self.pending_requests[:, 0] >= 0, 2].sum()
        return self.matches

    def warmup_clear(self):
        self.matches = np.empty((0, 5), dtype=int)  # ID demand, supply, date, type demand, supply
        self.pending_requests = np.empty(shape=(0, 5), dtype=int)  # 5th column = matched or not
        self.pr_allo_abs = np.empty(shape=(0, len(self.antigens.alloantibody_freqs)), dtype=bool)
        self.immediately_unmet_requests = np.empty(shape=(0, 6), dtype=int)
        self.num_matches = 0
        self.scd_shortages = 0

    def clear_forecasts(self):
        self.forecast_units = np.empty(shape=(0, 3), dtype=int)
        self.forecast_requests = np.empty(shape=(0, 5), dtype=int)  # 5th column = matched or not
        self.fr_allo_abs = np.empty(shape=(0, len(self.antigens.alloantibody_freqs)), dtype=bool)

    def push_update_to_inventory(self, inventory):
        if self._todays_matches.size <= 0:
            return
        i = np.isin(self.copy_of_inventory[:, 0], self._todays_matches[:, 1], assume_unique=True)
        _matched_units = self.copy_of_inventory[i]
        inventory.remove_from_store(_matched_units)

    def measure_mismatches(self, demand_phens, supply_phens):
        mismatched = supply_phens > demand_phens
        return mismatched

    def measure_cumulative_alloimmunisation(self, mismatched):
        cum_alloimmunisations = mismatched[:, 3:].sum(axis=0) * self.antigens.allo_risk
        return cum_alloimmunisations

    def measure_substitutions(self, demand_phens, supply_phens):
        subs = supply_phens < demand_phens
        return subs

    def _measure_stock_levels(self, units_phen):
        if self.current_date <= 1:
            self.stock_levels = []
        phens = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 1], [0, 1, 0], [1, 1, 1], [1, 1, 0], [0, 0, 1], [0, 0, 0]])
        stocks = [(units_phen == phen).all(axis=1).sum() for phen in phens]
        self.stock_levels.append(stocks)
        
    def _measure_stock_levels2(self, supply: np.ndarray, watched_antigens: np.ndarray, watched_phenotypes: np.ndarray) -> None:
        """Measure stock levels of watched phenotypes.
        
        Measures and then stores the stock levels for strategeic antigen combinations.
        These stock levels are measured as a percentage of the total stock of the supply.
        
        :param ndarray supply: 1-D integer array of antigen phenotypes of the supply
        :param ndarray antigen_combinations: 1-D integer array of masks selecting the antigens in phenotype combinations to watch
        :param ndarray watched_phenotypes: 1-D integer array of phenotype combinations to watch
        """
        if self.current_date <= 1:
            self.stock_levels2 = []
        contains_phenotype_combo = supply & watched_antigens[:, None] == watched_phenotypes[:, None]
        stock_levels = contains_phenotype_combo.sum(axis=1)
        total_stock = len(supply)
        stock_levels = stock_levels / total_stock
        self.stock_levels2.append(stock_levels)

    def _measure_abod_crossmatch(self, i, j, units_phen, reqs_phen, remove_dummy_demand=True):
        from BSCSimulator.util import list_of_permutations

        if remove_dummy_demand:
            i = i[self._todays_matches[:, 0] >= 0]
            j = j[self._todays_matches[:, 0] >= 0]

        dons = units_phen[i, :3]
        pats = reqs_phen[j, :3]
        phens_joined = np.hstack((dons, pats))
        if self.abo_cm_combos is None:
            combs = np.array(list_of_permutations([(0, 1)] * 6))
            self.abo_cm_combos = combs
        else:
            combs = self.abo_cm_combos
        cm_count = np.zeros(len(combs))
        unique, counts = np.unique(phens_joined, axis=0, return_counts=True)
        for i, u in enumerate(unique):
            cm_count[(combs == u).all(axis=1)] += counts[i]
        self.abo_cm_counts += cm_count
