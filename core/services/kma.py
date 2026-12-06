"""
Python research implementation of the Komodo Mlipir search mechanics.

IMPORTANT FOR THESIS USE:
The official KMA publication and MATLAB reference implementation are the
authoritative sources. This Python module is a transparent, independently
written adaptation of the described big-male, female and small-male movements.
Before claiming numerical equivalence with the original KMA, validate each
movement equation and parameter against the paper/source code and document
any deviations. Do not describe this file as the authors' official code.
"""
import numpy as np

class KomodoMlipir:
    def __init__(self, population_size=20, iterations=30, random_state=42):
        if population_size < 5:
            raise ValueError("population_size minimal 5")
        if iterations < 1:
            raise ValueError("iterations minimal 1")
        self.population_size = population_size
        self.iterations = iterations
        self.rng = np.random.default_rng(random_state)
        self.history = []

    def optimize(self, objective, bounds, observer=None):
        bounds = np.asarray(bounds, dtype=float)
        lower, upper = bounds[:, 0], bounds[:, 1]
        dim = len(bounds)
        if dim == 0:
            raise ValueError("Search space kosong")
        pop = self.rng.uniform(lower, upper, (self.population_size, dim))
        fitness = np.array([objective(ind, 0, i, "initial") for i, ind in enumerate(pop)], dtype=float)
        if observer:
            observer(0, pop.copy(), fitness.copy())
        best_idx = int(np.argmin(fitness))
        best, best_fit = pop[best_idx].copy(), float(fitness[best_idx])

        for iteration in range(self.iterations):
            order = np.argsort(fitness)
            pop, fitness = pop[order], fitness[order]
            n_big = max(1, int(round(self.population_size * 0.2)))
            n_female = max(1, int(round(self.population_size * 0.3)))
            big_males = pop[:n_big].copy()
            females = pop[n_big:n_big + n_female].copy()
            small_males = pop[n_big + n_female:].copy()
            candidates, candidate_fitness = [], []
            candidate_sequence = 0

            # Big males: exploit their own position while retaining a
            # stochastic component for exploration.
            for male in big_males:
                r1, r2 = self.rng.random(dim), self.rng.random(dim)
                candidate = male + r1 * (best - male) + 0.15 * r2 * (upper - lower) * self.rng.normal(size=dim)
                candidate = np.clip(candidate, lower, upper)
                candidates.append(candidate)
                candidate_fitness.append(objective(candidate, iteration + 1, candidate_sequence, "big_male"))
                candidate_sequence += 1

            # Females: mate with a selected high-quality male or perform
            # a parthenogenesis-like perturbation.
            for female in females:
                if len(big_males) and self.rng.random() < 0.7:
                    mate = big_males[int(self.rng.integers(len(big_males)))]
                    alpha = self.rng.random(dim)
                    candidate = alpha * mate + (1.0 - alpha) * female
                else:
                    candidate = female + self.rng.normal(0, 0.1, dim) * (upper - lower)
                candidate = np.clip(candidate, lower, upper)
                candidates.append(candidate)
                candidate_fitness.append(objective(candidate, iteration + 1, candidate_sequence, "female"))
                candidate_sequence += 1

            # Small males "mlipir": follow a big male in a subset of
            # dimensions, leaving the remaining dimensions for diversification.
            for small in small_males:
                leader = big_males[int(self.rng.integers(len(big_males)))]
                mask = self.rng.random(dim) < 0.5
                candidate = small.copy()
                candidate[mask] = leader[mask] + self.rng.uniform(-0.1, 0.1, mask.sum()) * (upper[mask] - lower[mask])
                candidate[~mask] += self.rng.normal(0, 0.08, (~mask).sum()) * (upper[~mask] - lower[~mask])
                candidate = np.clip(candidate, lower, upper)
                candidates.append(candidate)
                candidate_fitness.append(objective(candidate, iteration + 1, candidate_sequence, "small_male"))
                candidate_sequence += 1

            # Elitist replacement and population self-adaptation:
            # combine old population and new movements, retain best candidates.
            if candidates:
                combined_pop = np.vstack([pop, np.asarray(candidates)])
                combined_fit = np.concatenate([fitness, np.asarray(candidate_fitness)])
                keep = np.argsort(combined_fit)[:self.population_size]
                pop, fitness = combined_pop[keep], combined_fit[keep]

            idx = int(np.argmin(fitness))
            if fitness[idx] < best_fit:
                best, best_fit = pop[idx].copy(), float(fitness[idx])
            self.history.append({"iteration": iteration + 1, "best_fitness": best_fit,
                                 "mean_fitness": float(np.mean(fitness)),
                                 "worst_fitness": float(np.max(fitness))})
            if observer:
                observer(iteration + 1, pop.copy(), fitness.copy())
        return best, best_fit, self.history
