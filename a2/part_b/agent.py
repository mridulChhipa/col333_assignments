import time
import numpy as np
from env import HighwayEnv, ACTION_DECREASE_SPEED

class Agent:

    def __init__(self, env: HighwayEnv, discount_factor = 0.99):
        """
        Initialize the agent.

        Args:
            env: The HighwayEnv environment. Students may use the
                 environment to access its parameters and dynamics.
        """

        self.env = env
        self.gamma = discount_factor

        self.rng = np.random.default_rng()
        self.num_states = self._or_zero(self.env.num_states)
        self.num_actions = self._or_zero(self.env.num_actions)
        self.num_lanes = self._or_zero(self.env.num_lanes)
        self.num_dist = self._or_zero(self.env.num_dist_states)
        self.num_speeds = self._or_zero(self.env.num_speed_states)

        # Q[speed, lane, d_0, ..., d_{num_lanes-1}, action]
        self.Q = np.zeros(
            (self.num_speeds, self.num_lanes)
            + (self.num_dist,) * self.num_lanes
            + (self.num_actions,)
        )


    def _or_zero(self, value):
        """Return value, or 0 if it is None."""
        return value if value is not None else 0


    def learn_policy(self, time_limit):
        """
        Learn a policy for controlling the car.

        Args:
            time_limit: Maximum time in seconds allowed for learning.

        The learned policy should be stored internally and used by
        `get_action()`.

        Returns:
            None
        """

        start = time.time()
        budget = max(0.95 * time_limit, time_limit - 2)
        gamma = self.gamma
        Q = self.Q
        num_actions = self.num_actions

        eps_min = 0.05
        
        # If the horizon is short, we want to explore more in the first half.
        span = 0.5 if gamma <= 0.8 else 1.0
        # Learning rate decays linearly from alpha_start to a small floor.
        alpha_start = 0.4
        alpha_floor = 0.05

        # Draw the random numbers for exploration in large batches and refill when the batch runs out.
        rng = self.rng
        buffer_size = 1 << 16
        rand_floats = rng.random(buffer_size)
        rand_actions = rng.integers(num_actions, size=buffer_size)
        ri = buffer_size

        ep = 0
        while True:
            elapsed = time.time() - start
            if elapsed >= budget:
                break

            frac = elapsed / budget
            eps = max(eps_min, 1.0 - min(1.0, frac / span))
            alpha = alpha_floor + (alpha_start - alpha_floor) * (1.0 - frac)

            # A fresh road every episode. 
            # Passing an explicit seed keeps the traffic near the car (a point mentioned on the piazza) and varies the layout from one episode to the next.
            self.env = HighwayEnv()
            speed, lane, min_dist = self.env.reset(seed=ep)
            ep += 1

            q_s = Q[(speed, lane, *min_dist)]
            done = False
            while not done:
                if ri >= buffer_size:
                    rand_floats = rng.random(buffer_size)
                    rand_actions = rng.integers(num_actions, size=buffer_size)
                    ri = 0

                if rand_floats[ri] < eps:
                    action = int(rand_actions[ri])
                else:
                    action = int(q_s.argmax())
                ri += 1

                (speed, lane, min_dist), reward, done = self.env.step(action)

                if done:
                    target = reward
                else:
                    q_nxt = Q[(speed, lane, *min_dist)]
                    target = reward + gamma * q_nxt.max()

                q_s[action] = (1.0 - alpha) * q_s[action] + alpha * target

                if not done:
                    # The next state's row becomes the current one, so we only look Q up once per step.
                    q_s = q_nxt


    def get_action(self, speed, lane, min_dist):
        """
        Select an action for the current state.

        Args:
            speed: Current speed of the controlled car.
            lane: Current lane of the controlled car.
            min_dist: A list where min_dist[i] represents the minimum
                distance between the controlled car and another car
                in lane i.

        Returns:
            int: An action from the following set:

                ACTION_INCREASE_SPEED = 0
                ACTION_DECREASE_SPEED = 1
                ACTION_INCREASE_LANE = 2
                ACTION_DECREASE_LANE = 3
                ACTION_NO_OP = 4
        """

        q_s = self.Q[(speed, lane, *min_dist)]

        # A state we never visited is still all zeros; slow down as a safe default.
        if not q_s.any():
            return ACTION_DECREASE_SPEED

        return int(q_s.argmax())
