from collections import deque
from time import monotonic

import numpy as np


class Agent:

    def __init__(self, layout_file, prob_file):
        """
        Initialize the agent.

        Args:
            layout_file: Path to the grid layout file.
            prob_file: Path to the file containing environment probabilities.

        You may use this function to:
            - Read and store the grid layout.
            - Read and store transition probabilities.
            - Identify important locations such as the fort.
            - Construct the state space and transition model.
            - Initialize any data structures required for learning.
        """

        with open(layout_file, 'r') as f:
            self.layout = [line.strip() for line in f.readlines()]

        self.N = len(self.layout)

        self.treasure_locations = []
        self.pirate_locations = [(-1, -1), (-1, -1)]
        for i, row in enumerate(self.layout):
            for j, cell in enumerate(row):
                if cell == 'F':
                    self.F = (i, j)
                if cell == 'S':
                    self.S = (i, j)

                if cell == 'T':
                    self.treasure_locations.append((i, j))

                if cell == '1':
                    self.pirate_locations[0] = (i, j)
                if cell == '2':
                    self.pirate_locations[1] = (i, j)

        self.ship_cells = set('SWTF12!')
        self.pirate_cells = set('12!')

        self.regions = [[], []]

        self.bfs(self.pirate_locations[0][0], self.pirate_locations[0][1], self.regions[0])
        self.bfs(self.pirate_locations[1][0], self.pirate_locations[1][1], self.regions[1])

        with open(prob_file, 'r') as f:
            self.ps = float(f.readline().strip())

            self.p1 = [float(x) for x in f.readline().strip().split()]
            self.p2 = [float(x) for x in f.readline().strip().split()]

            self.Rs, self.Rt, self.Rf, self.Rp = [float(x) for x in f.readline().strip().split()]

            self.gamma = float(f.readline().strip())

        self.dirs = [(1, 0), (-1, 0), (0, -1), (0, 1)]

        self.cells = list(self.distances([self.S]))
        self.cell_idx = {c: i for i, c in enumerate(self.cells)}
        self.region_idx = [{c: i for i, c in enumerate(r)} for r in self.regions]
        self.treasure_bit = {t: 1 << i for i, t in enumerate(self.treasure_locations)}

        self.build_model()


    def bfs(self, x, y, region):
        """
        Perform a breadth-first search to identify the region of the pirate.

        Args:
            x: The x-coordinate of the pirate's location.
            y: The y-coordinate of the pirate's location.
            region: A list to store the cells in the pirate's region.

        Returns:
            None
        """

        visited = {(x, y)}
        queue = deque([(x, y)])
        while queue:
            cx, cy = queue.popleft()
            region.append((cx, cy))
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.N and 0 <= ny < self.N and self.layout[nx][ny] in self.pirate_cells and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append((nx, ny))


    def distances(self, sources):
        """Return the fewest ship moves from each reachable cell to the nearest cell in sources."""
        dist = {s: 0 for s in sources}
        queue = deque(sources)
        while queue:
            cx, cy = queue.popleft()
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.N and 0 <= ny < self.N and self.layout[nx][ny] in self.ship_cells and (nx, ny) not in dist:
                    dist[(nx, ny)] = dist[(cx, cy)] + 1
                    queue.append((nx, ny))
        return dist


    def step_check(self, pos, d, allowed):
        x, y = pos[0] + d[0], pos[1] + d[1]
        if 0 <= x < self.N and 0 <= y < self.N and self.layout[x][y] in allowed:
            return (x, y)
        return pos

    def pirate_transition_matrix(self, region, index, probabilities):
        matrix = np.zeros((len(region), len(region)))
        for cell_i, p in enumerate(region):
            for dir, pr in zip(self.dirs, probabilities):
                cell_j = index[self.step_check(p, dir, self.pirate_cells)]
                matrix[cell_i, cell_j] += pr
        return matrix

    def build_model(self):
        nS = len(self.cells)
        nT = 1 << len(self.treasure_locations)

        self.nxt = np.array([
            [self.cell_idx[self.step_check(c, d, self.ship_cells)] for d in self.dirs]
            for c in self.cells
        ])

        self.pir1_mat = self.pirate_transition_matrix(self.regions[0], self.region_idx[0], self.p1)
        self.pir2_mat = self.pirate_transition_matrix(self.regions[1], self.region_idx[1], self.p2)
        self.pir2_mat_trans = self.pir2_mat.T.copy()

        sid = np.array([x * self.N + y for x, y in self.cells])
        r1 = np.array([x * self.N + y for x, y in self.regions[0]])
        r2 = np.array([x * self.N + y for x, y in self.regions[1]])
        on1 = sid[:, None, None] == r1[None, :, None]
        on2 = sid[:, None, None] == r2[None, None, :]
        caught = on1 | on2

        fort = np.zeros(nS, dtype=bool)
        if self.F in self.cell_idx:
            fort[self.cell_idx[self.F]] = True
        fort = np.broadcast_to(fort[:, None, None], caught.shape)

        alive = ~caught & ~fort
        self.keep = self.gamma * alive
        self.base = self.Rs + np.where(caught, self.Rp, np.where(fort, self.Rf, 0.0))

        masks = np.arange(nT)
        self.trs = []
        for location, bit in self.treasure_bit.items():
            s = self.cell_idx.get(location)
            if s is None:
                continue
            ix = np.flatnonzero((masks & bit) != 0)
            tn = masks[ix] & ~bit
            self.trs.append((s, ix, tn, self.keep[s], self.base[s], self.Rt * alive[s]))

        self.V = np.zeros((nT, nS, len(self.regions[0]), len(self.regions[1])))

    def extract_policy(self):
        G = self.ship_outcomes(self.V)
        pick = G.argmax(axis=2) if self.ps >= 0.25 else G.argmin(axis=2)
        self.pi = pick.astype(np.int8)

    def ship_outcomes(self, V):
        U = V * self.keep + self.base
        for s, ix, tn, ks, bs, add in self.trs:
            U[ix, s] = V[tn, s] * ks + bs + add
        E = np.matmul(self.pir1_mat, U) @ self.pir2_mat_trans
        return E[:, self.nxt]

    def backup(self, V):
        G = self.ship_outcomes(V)
        spread = (1.0 - self.ps) / 3
        edge = self.ps - spread
        best = G.max(axis=2) if edge >= 0 else G.min(axis=2)
        return spread * G.sum(axis=2) + edge * best


    def get_action(self, ship_location, pirate_locations, treasure_locations) -> int:
        """
        Choose an action for the current state.

        Args:
            ship_location: Tuple (x, y) representing the current
                location of the ship.

            pirate_locations: List containing the locations of all
                pirates. There can be at most 2 pirates.

            treasure_locations: List containing the locations of all
                treasures. There can be at most 2 treasures.

        Returns:
            An integer representing the selected action:

                0 -> UP
                1 -> DOWN
                2 -> LEFT
                3 -> RIGHT

        Note:
            This function may be called multiple times after
            `learn_policy()` has been executed.
        """

        t = 0
        for locations in treasure_locations:
            t |= self.treasure_bit[tuple(locations)]
        s = self.cell_idx[tuple(ship_location)]
        p1 = self.region_idx[0][tuple(pirate_locations[0])]
        p2 = self.region_idx[1][tuple(pirate_locations[1])]
        return int(self.pi[t, s, p1, p2])

    def learn_policy(self, time):
        """
        Learn a policy for navigating the Treasure Hunt environment.

        Args:
            time: Maximum time (in seconds) allowed for learning.

        The learned policy should be stored internally by the agent
        and subsequently used by `get_action()`.

        Returns:
            None
        """

        start = monotonic()
        budget = max(0.9 * time, time - 5)
        deadline = start + budget
        sweep = 0.0

        while True:
            begin = monotonic()
            if begin + 2 * sweep >= deadline:
                break

            self.V = self.backup(self.V)
            sweep = monotonic() - begin

        self.extract_policy()
