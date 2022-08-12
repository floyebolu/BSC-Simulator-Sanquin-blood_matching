import numpy as np


class SimulationManager:

    def __init__(self, antigens, demand, supply, matching, inventory, warm_up, horizon, cool_down, replications: int = 100, seed=0xBADBEEF) -> None:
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

    def do_simulations(self):
        _seed = self.seed
        for i in range(self.n):
            if i != 0:
                _seed = (_seed + 1)
            self.seeds.append(_seed)
            rng = np.random.default_rng(_seed)
            clocks = [self.demand(), self.supply(), self.matching(), self.inventory()]
            timing = [self.warm_up, self.horizon, self.cool_down]
            sim = Simulation(self, self.antigens, *clocks, *timing, clocks, rng)
            sim.simulate()
            self.simulations.append(sim)
        return self.simulations


class Simulation:

    def __init__(self, manager, antigens, demand, supply, matching, inventory, warm_up, horizon, cool_down,
                 clocks=None, rng=None) -> None:
        self.clocks = clocks if clocks is not None else [demand, supply, matching, inventory]
        self.warm_up = warm_up
        self.horizon = horizon
        self.cool_down = cool_down
        self.rng = rng if rng is not None else np.random.default_rng()
        self.manager = manager
        self.antigens = antigens
        self.demand = demand
        self.supply = supply
        self.matching = matching
        self.inventory = inventory
        self.time = 0

    def simulate(self):
        while self.time < self.horizon:
            self.tick()
            donated_units = self.supply.supply(rng=self.rng)
            self.inventory.add_to_store(donated_units)
            if self.warm_up < self.time <= (self.horizon - self.cool_down):
                new_requests = self.demand.demand(rng=self.rng)
                self.matching.receive_new_requests(new_requests)
                self.matching.get_inventory(self.inventory)
                self.matching.matching_algorithm()
                self.matching.update_matches()
                self.matching.push_update_to_inventory(self.inventory)
                self.matching.remove_matched_requests()
            self.matching.track_unmatched_requests()
            self.inventory.remove_expired_units()


    def tick(self):
        self.time += 1
        for clock in self.clocks:
            clock.tick()
