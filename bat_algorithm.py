import numpy as np

class BatAlgorithm:
    def __init__(
        self,
        fitness_func,
        n_bats=30,
        dim=2,
        max_iter=100,
        fmin=0.0,
        fmax=2.0,
        A=1.0,
        r=0.5,
        lower_bound=-10,
        upper_bound=10
    ):
        self.fitness_func = fitness_func
        self.n_bats = n_bats
        self.dim = dim
        self.max_iter = max_iter

        self.fmin = fmin
        self.fmax = fmax
        self.A = A
        self.r = r

        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

        self.positions = np.random.uniform(
            lower_bound, upper_bound, (n_bats, dim)
        )
        self.velocities = np.zeros((n_bats, dim))
        self.fitness = np.array(
            [fitness_func(pos) for pos in self.positions]
        )

        best_index = np.argmax(self.fitness)
        self.best_position = self.positions[best_index].copy()
        self.best_fitness = self.fitness[best_index]

    def optimize(self):
        convergence = []

        for t in range(self.max_iter):
            for i in range(self.n_bats):
                beta = np.random.rand()
                frequency = self.fmin + (self.fmax - self.fmin) * beta

                self.velocities[i] += (
                    self.positions[i] - self.best_position
                ) * frequency

                self.positions[i] += self.velocities[i]
                self.positions[i] = np.clip(
                    self.positions[i],
                    self.lower_bound,
                    self.upper_bound
                )

                # Local search
                if np.random.rand() > self.r:
                    self.positions[i] = (
                        self.best_position +
                        0.01 * np.random.randn(self.dim)
                    )

                new_fitness = self.fitness_func(self.positions[i])

                # Acceptance criterion
                if (
                    new_fitness > self.fitness[i]
                    and np.random.rand() < self.A
                ):
                    self.fitness[i] = new_fitness

            # Update global best
            best_index = np.argmax(self.fitness)
            self.best_position = self.positions[best_index].copy()
            self.best_fitness = self.fitness[best_index]

            # Update loudness and pulse rate
            self.A *= 0.95
            self.r *= (1 - np.exp(-0.01 * t))

            convergence.append(self.best_fitness)

        return self.best_position, convergence, self.positions
