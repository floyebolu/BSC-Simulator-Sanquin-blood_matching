import numpy as np


class SimulationManager:

    def __init__(self) -> None:
        pass


class Simulation:

    def __init__(
            self, manager, antigens, demand, supply, matching, inventory, warm_up, horizon, cool_down, clocks=None,
            rng=None) -> None:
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
            self.inventory.remove_expired_units()
            num_donors = self.rng.poisson(5)
            donated_units = self.supply.supply(num_donors, self.rng)
            self.inventory.add_to_store(donated_units)
            if self.warm_up < self.time <= (self.horizon - self.cool_down):
                num_requests = self.rng.poisson(2)
                new_requests = self.demand.demand(num_requests, self.rng)
                self.matching.receive_new_requests(new_requests)
                self.matching.get_inventory(self.inventory)
                self.matching.default_matching()
                self.matching.update_matches()
                self.matching.push_update_to_inventory(self.inventory)
                self.matching.remove_matched_requests()

    def tick(self):
        self.time += 1
        for clock in self.clocks:
            clock.tick()
