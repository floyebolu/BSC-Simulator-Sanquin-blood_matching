from multiprocess import Pool
import numpy as np
from tqdm import tqdm
import traceback


class SimulationManager:

    def __init__(self, antigens, demand, supply, matching, inventory, warm_up, horizon, cool_down,
                 replications: int = 100, seed=0xBADBEEF) -> None:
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

    def do_simulations(self):
        _seed = self.seed
        for i in tqdm(range(self.n)):
            if i != 0:
                _seed = _seed + 17
            self.seeds.append(_seed)
            rng = np.random.default_rng(_seed)
            clocks = [self.demand(), self.supply(), self.matching(), self.inventory()]
            timing = [self.warm_up, self.horizon, self.cool_down]
            sim = Simulation(self.antigens, *clocks, *timing, clocks, rng)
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
            sim = Simulation(self.antigens, *clocks, *timing, clocks, rng)
            _to_simulate.append(sim)
        
        p = Pool(workers)
        _simulated = p.map(simulate, _to_simulate, self.n//workers)
        self.simulations = _simulated
        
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
        # self.failures['num'] = self.n - n
        self.failures.update({'num': self.n - n, 'seeds': fails})


def simulate(sim):
    sim.simulate()
    return sim


class Simulation:

    def __init__(self, antigens, demand, supply, matching, inventory, warm_up, horizon, cool_down,
                 clocks=None, rng=None) -> None:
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

    def simulate(self):
        try:
            while self.time < self.horizon:
                self.tick()
                if self.time == 1:
                    self.inventory.initialise_inventory(self.supply.supply, self.rng)
                donated_units = self.supply.supply(rng=self.rng)
                self.inventory.add_to_store(donated_units)

                new_requests, abs_mask = self.demand.demand(rng=self.rng)
                self.matching.receive_new_requests(new_requests, abs_mask)
                self.matching.get_inventory(self.inventory)
                self.matching.matching_algorithm()
                self.matching.update_matches()
                self.matching.push_update_to_inventory(self.inventory)
                self.matching.remove_matched_requests()

                if self.warm_up == self.time:
                    self.demand.total_requested_units = 0
                    self.matching.warmup_clear()
                self.matching.track_unmatched_requests()
                self.inventory.remove_expired_units()
        except RuntimeError as e:
            self.failed = True
            traceback.print_exception(e)
        # print('.')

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
        self.stats = mismatches.mean(axis=0), cum_allo, substitutions.mean(axis=0), shortages, stocks, abo_cm
        # print(f'SCD shortage is {self.matching.scd_shortages}.\n')
