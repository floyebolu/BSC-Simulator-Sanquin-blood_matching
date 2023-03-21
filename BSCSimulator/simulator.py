import os
import time
import traceback

import numpy as np
from multiprocess import Pool
from tqdm import tqdm


class SimulationManager:

    def __init__(self, antigens, demand, supply, matching, inventory, warm_up, horizon, cool_down,
                 replications: int = 100, seed=0xBADBEEF, precomputed_infolder=None, future_demand=False,
                 future_supply=False) -> None:
        self.n = replications
        self.antigens = antigens
        self.demand = demand
        self.supply = supply
        self.matching = matching
        self.inventory = inventory
        self.warm_up = warm_up
        self.horizon = horizon
        self.cool_down = cool_down
        self.simulations = []
        self.seed = seed
        self.seeds = []
        self.failures = {'num': 0, 'seeds': []}
        self.precompute_infolder = precomputed_infolder
        self.forecast_demand = future_demand
        self.forecast_supply = future_supply

    def do_simulations(self):
        _seed = self.seed
        for i in tqdm(range(self.n)):
            if i != 0:
                _seed = _seed + 17
            self.seeds.append(_seed)
            rng = np.random.default_rng(_seed)
            clocks = [self.demand(), self.supply(), self.matching(), self.inventory()]
            timing = [self.warm_up, self.horizon, self.cool_down]
            sim = Simulation(self.antigens, *clocks, *timing, clocks, rng, self.forecast_demand, self.forecast_supply)
            sim.computed_vars_file = None if self.precompute_infolder is None else os.path.join(
                self.precompute_infolder, f'{i:05d}_{_seed:#X}_randvars.npz')
            sim.simulate()
            self.simulations.append(sim)
        return self.simulations

    def do_simulations_parallel(self, workers):
        _seed = self.seed
        _to_simulate = []
        for i in range(self.n):
            if i != 0:
                _seed = _seed + 17
            self.seeds.append(_seed)
            rng = np.random.default_rng(_seed)
            clocks = [self.demand(), self.supply(), self.matching(), self.inventory()]
            timing = [self.warm_up, self.horizon, self.cool_down]
            sim = Simulation(self.antigens, *clocks, *timing, clocks, rng, self.forecast_demand, self.forecast_supply)
            sim.computed_vars_file = None if self.precompute_infolder is None else os.path.join(
                self.precompute_infolder, f'{i:05d}_{_seed:#X}_randvars.npz')
            _to_simulate.append(sim)

        p = Pool(workers)
        _simulated = p.map(simulate, _to_simulate, chunksize=min(30, self.n // workers))
        p.close()
        p.terminate()
        self.simulations = _simulated

        return self.simulations

    def _pre_compute(self, i, seed):
        rng = np.random.default_rng(seed)
        clocks = [self.demand(), self.supply(), self.matching(), self.inventory()]
        timing = [self.warm_up, self.horizon, self.cool_down]
        sim = Simulation(self.antigens, *clocks, *timing, clocks, rng)
        sim.pre_compute_random_vars()
        time.sleep(0.001)

        filename = f"{i:05d}_{seed:#X}_randvars"
        filename = os.path.join(self.precompute_outfolder, filename)
        np.savez_compressed(filename, **sim.precomputed_vars)
        if i + 1 % 10 == 0:
            print(i, end=' >> ')
        del sim
        return filename

    def do_precompute(self, workers=1):
        _seed = self.seed
        args = []
        if workers > 1:
            for i in range(self.n):
                if i != 0:
                    _seed = _seed + 17
                self.seeds.append(_seed)
                args.append((i, _seed))

            p = Pool(workers)
            outs = p.starmap(self._pre_compute, args, self.n // workers)
            p.close()
            p.terminate()
        else:
            for i in tqdm(range(self.n)):
                if i != 0:
                    _seed = _seed + 17
                self.seeds.append(_seed)
                rng = np.random.default_rng(_seed)
                clocks = [self.demand(), self.supply(), self.matching(), self.inventory()]
                timing = [self.warm_up, self.horizon, self.cool_down]
                sim = Simulation(self.antigens, *clocks, *timing, clocks, rng)
                sim.pre_compute_random_vars()
                self.simulations.append(sim)
        return self.simulations

    def statistics(self):
        mismatch = []
        allo = []
        subs = []
        shorts = []
        stocks = []
        abo_cm = []
        fails = []
        for i, sim in enumerate(self.simulations):
            if sim.failed:
                fails.append(self.seeds[i])
                continue
            sim.final_statistics()
            m, a, s, sh, st, cm = sim.stats
            mismatch.append(m)
            allo.append(a)
            subs.append(s)
            shorts.append(sh)
            stocks.append(st)
            abo_cm.append(cm)
        n = len(mismatch)
        self.mismatches = np.mean(mismatch, axis=0), np.std(mismatch, axis=0) / np.sqrt(n)
        self.allo = np.mean(allo, axis=0), np.std(allo, axis=0) / np.sqrt(n)
        self.subs = np.mean(subs, axis=0), np.std(subs, axis=0) / np.sqrt(n)
        self.shorts = np.mean(shorts), np.std(shorts) / np.sqrt(n)
        self.stocks = np.mean(stocks, axis=0), np.std(stocks, axis=0) / np.sqrt(n)
        self.abo_cm = np.mean(abo_cm, axis=0), np.std(abo_cm, axis=0) / np.sqrt(n)
        self.failures.update({'num': self.n - n, 'seeds': fails})


def simulate(sim):
    time.sleep(0.2)
    sim.simulate()
    return sim


class Simulation:

    def __init__(self, antigens, demand, supply, matching, inventory, warm_up, horizon, cool_down,
                 clocks=None, rng=None, forecast_demand=False, forecast_supply=False) -> None:
        self.clocks = clocks if clocks is not None else [demand, supply, matching, inventory]
        self.warm_up = warm_up
        self.horizon = horizon
        self.cool_down = cool_down
        self.rng = rng if rng is not None else np.random.default_rng()
        self.antigens = antigens
        self.demand = demand
        self.supply = supply
        self.matching = matching
        self.inventory = inventory
        self.time = 0
        self.stats = None
        self.failed = False
        self.precomputed_vars = None
        self.computed_vars_file = None
        self._loaded_vars = None
        self._loaded_vars_strides = None
        self._forecast_demand = forecast_demand
        self._forecast_supply = forecast_supply
        self._forecast_rng = np.random.default_rng(20220228)

    def simulate(self):
        try:
            self._open_loaded_vars()
            while self.time < self.horizon:
                self.tick()
                if self.time == 1:
                    self.inventory.initialise_inventory(self.supply.supply, self.rng)
                donated_units = self.supply.supply(rng=self.rng)
                self.inventory.add_to_store(donated_units)

                new_requests, abs_mask = self.demand.demand(rng=self.rng)
                self.matching.receive_new_requests(new_requests, abs_mask)
                self.matching.get_inventory(self.inventory)
                # TODO: Extract days forecast and shows to constructor
                forecasts = self.get_n_days_forecast(7)
                forecasts = self._randomise_forecast(forecasts, shows=1)
                if forecasts is not None:
                    self.matching.get_forecasts(*forecasts)
                self.matching.matching_algorithm()
                self.matching.update_matches()
                self.matching.push_update_to_inventory(self.inventory)
                self.matching.remove_matched_requests()
                self.matching.clear_forecasts()

                if self.warm_up == self.time:
                    self.demand.total_requested_units = 0
                    # self.matching.warmup_clear()
                self.matching.track_unmatched_requests()
                self.inventory.remove_expired_units()
        except RuntimeError as e:
            self.failed = True
            traceback.print_exception(e)
        finally:
            self._close_loaded_vars()

    def tick(self):
        self.time += 1
        for clock in self.clocks:
            clock.tick()

    def final_statistics(self):
        """
        Uses historical matches to measure mismatches, alloimmunisations, and substituions.
        """
        matched_demand = self.antigens.convert_to_binarray(self.matching.matches[:, 3])
        matched_supply = self.antigens.convert_to_binarray(self.matching.matches[:, 4])
        mismatches = self.matching.measure_mismatches(matched_demand, matched_supply)
        cum_allo = self.matching.measure_cumulative_alloimmunisation(mismatches)
        substitutions = self.matching.measure_substitutions(matched_demand, matched_supply)
        shortages = self.demand.total_requested_units - self.matching.num_matches
        stocks = np.array(self.matching.stock_levels)
        abo_cm = self.matching.abo_cm_counts
        self.stats = mismatches.sum(axis=0), cum_allo, substitutions.sum(axis=0), shortages, stocks, abo_cm
        # Save the first 10 days of matches to a tsv file
        ten_days_matches = self.matching.matches[self.matching.matches[:, 2] <= 10]
        import pandas as pd
        ten_days_matches_df = pd.DataFrame(ten_days_matches)
        ten_days_matches_df.to_csv(
           'out/experiments/exp3/20230320/Extended17-17_ten_days_matches.tsv', sep='\t', index=False)

        
    def pre_compute_random_vars(self):
        starting_inventory = None
        units = []
        requests = []
        requests_Abs = []
        strides = []
        while self.time < self.horizon:
            self.tick()
            if self.time == 1:
                self.inventory.initialise_inventory(self.supply.supply, self.rng)
                starting_inventory = self.inventory.store
            donated_units = self.supply.supply(rng=self.rng)
            units.append(donated_units)
            new_requests, abs_mask = self.demand.demand(rng=self.rng)
            requests.append(new_requests)
            requests_Abs.append(abs_mask)
            # Fix for precompute vals
            strides.append((len(donated_units), len(new_requests)))
        self.precomputed_vars = {'start_inventory': np.vstack(starting_inventory), 'units': np.vstack(units),
                                 'requests': np.vstack(requests), 'requests_Abs': np.vstack(requests_Abs),
                                 'strides': np.vstack(strides)}

    def _open_loaded_vars(self):
        if self.computed_vars_file is None:
            return
        self._loaded_vars = np.load(self.computed_vars_file, mmap_mode='r')
        # Hack for fixing error with strides data
        # TODO: Redo the precomputation so this hack can be removed
        strides = self._loaded_vars['strides'].copy()
        strides[:, 1] = 41
        self._loaded_vars_strides = strides.cumsum(axis=0)
        # self._loaded_vars_strides = self._loaded_vars['strides'].cumsum(axis=0)

    def _close_loaded_vars(self):
        if self._loaded_vars is not None:
            del self._loaded_vars_strides
            self._loaded_vars.close()

    def get_n_days_forecast(self, n=1):
        if self._loaded_vars is None or self.time >= self.horizon:
            return
        start = self.time - 1
        end = min(self.horizon - 1, self.time - 1 + n)
        slice_start = self._loaded_vars_strides[start]
        slice_end = self._loaded_vars_strides[end]
        units = self._loaded_vars['units'][slice_start[0]:slice_end[0], :]
        # Hacky fixes
        # TODO: Redo the precomputation so this hack can be removed
        requests = self._loaded_vars['requests'][slice_start[1]:slice_end[1] - 8, :]
        requests_Abs = self._loaded_vars['requests_Abs'][slice_start[1]:slice_end[1] - 8, :]
        non_dummy = requests[:, 0] != -1
        requests = requests[non_dummy, :]
        requests_Abs = requests_Abs[non_dummy, :]
        return units, (requests, requests_Abs)

    def _randomise_forecast(self, forecast, shows=0.8):
        if forecast is None:
            return forecast
        units, (requests, requests_Abs) = forecast
        all_units_false = np.full(len(units), False, dtype=bool)
        all_reqs_false = np.full(len(requests), False, dtype=bool)
        # TODO: Parameterise this, how many donors/patients from forecast are expected to show-up
        num_show_units = int(shows * len(units))
        if num_show_units == len(units):
            chosen_units = np.arange(num_show_units)
        else:
            chosen_units = self._forecast_rng.choice(len(units), num_show_units, replace=False)

        num_show_reqs = int(shows * len(requests))
        if num_show_reqs == len(requests):
            chosen_reqs = np.arange(num_show_reqs)
        else:
            chosen_reqs = self._forecast_rng.choice(len(requests), num_show_reqs, replace=False)

        if not self._forecast_supply:
            chosen_units = all_units_false
        if not self._forecast_demand:
            chosen_reqs = all_reqs_false
        show_units = units[chosen_units, :]
        show_reqs = requests[chosen_reqs, :]
        show_Abs = requests_Abs[chosen_reqs, :]
        return show_units, (show_reqs, show_Abs)
