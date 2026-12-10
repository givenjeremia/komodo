
"""
komodo-mlipir-algorithm==1.0.2
https://pypi.org/project/komodo-mlipir-algorithm/
Package melakukan maximization, sedangkan training service menggunakan
RMSE minimization. Oleh karena itu objective dikonversi menjadi -RMSE.

Antarmuka kompatibel:
    optimizer = KomodoMlipir(
        population_size=20,
        iterations=30,
        random_state=42,
    )

    best, best_fit, history = optimizer.optimize(
        objective=objective,
        bounds=bounds,
        observer=observer,
    )
"""

from __future__ import annotations
import numpy as np
from optimizer import KMA

class KomodoMlipir:
    def __init__(self,population_size=20,iterations=30,random_state=42,adaptive_schema=True,min_population=5, max_population=None,verbose=False):
        if population_size < 5:
            raise ValueError("population_size minimal 5")

        if iterations < 1:
            raise ValueError("iterations minimal 1")

        if min_population < 5:
            raise ValueError("min_population minimal 5")

        if max_population is None:
            max_population = population_size * 4

        if max_population < min_population:
            raise ValueError(
                "max_population tidak boleh lebih kecil dari min_population"
            )

        self.population_size = int(population_size)
        self.iterations = int(iterations)
        self.random_state = random_state

        self.adaptive_schema = bool(adaptive_schema)
        self.min_population = int(min_population)
        self.max_population = int(max_population)
        self.verbose = bool(verbose)

        self.history = []
        self.optimizer = None
        self.results = None

    @staticmethod
    def _normalize_history(raw_history):
        """
        Mengubah history package menjadi format history ang konsisten untuk Komodo ML Platform.
        """
        history = []

        if not isinstance(raw_history, dict):
            return history

        best_values = raw_history.get("best_fitness", [])
        mean_values = raw_history.get("mean_fitness", [])

        if best_values is None:
            best_values = []

        if mean_values is None:
            mean_values = []

        best_values = np.asarray(best_values).reshape(-1)
        mean_values = np.asarray(mean_values).reshape(-1)

        for index, best_value in enumerate(best_values):
            # Library memaksimalkan -RMSE.
            best_rmse = -float(best_value)

            mean_rmse = None
            if index < len(mean_values):
                mean_rmse = -float(mean_values[index])

            history.append({
                "iteration": index + 1,
                "best_fitness": best_rmse,
                "mean_fitness": mean_rmse,
            })

        return history

    def optimize(self, objective, bounds, observer=None):
        """
        ----------
        objective : callable
            Fungsi objective lama dengan signature:
                objective(individual, iteration, sequence, phase)

            Return:
                RMSE (nilai yang diminimalkan).

        bounds : list | ndarray
            Batas pencarian setiap parameter:
                [(lower, upper), ...]

        observer : callable, optional
            Callback kompatibilitas:
                observer(iteration, population, fitness)

            Karena package tidak menyediakan callback per generasi,
            observer dipanggil satu kali setelah optimasi selesai.

        Returns
        -------
        best : ndarray
            Solusi parameter terbaik.

        best_fit : float
            Nilai RMSE terbaik.

        history : list
            Riwayat konvergensi.
        """

        bounds = np.asarray(bounds, dtype=float)

        if bounds.ndim != 2 or bounds.shape[1] != 2:
            raise ValueError(
                "bounds harus berbentuk array (n_dimensions, 2)"
            )

        if len(bounds) == 0:
            raise ValueError("Search space kosong")

        if not np.all(np.isfinite(bounds)):
            raise ValueError("Bounds harus berupa angka finite")

        lower = bounds[:, 0]
        upper = bounds[:, 1]

        if np.any(lower >= upper):
            raise ValueError(
                "Setiap lower bound harus lebih kecil dari upper bound"
            )

        search_space = [
            (float(low), float(high))
            for low, high in bounds
        ]

        evaluation_count = 0

        def fitness_function(individual):
            """
            Adapter objective RMSE menjadi maximization fitness.
            """
            nonlocal evaluation_count

            individual = np.asarray(individual, dtype=float)

            rmse = objective(
                individual,
                0,
                evaluation_count,
                "kma",
            )

            evaluation_count += 1

            rmse = float(rmse)

            if not np.isfinite(rmse):
                return -1e100

            return -rmse

        self.optimizer = KMA(
            population_size=self.population_size,
            fitness_function=fitness_function,
            search_space=search_space,
            max_iterations=self.iterations,
            random_state=self.random_state,
        )

        self.optimizer.fit(
            adaptive_schema=self.adaptive_schema,
            min_population=self.min_population,
            max_population=self.max_population,
            verbose=self.verbose,
        )

        self.results = self.optimizer.get_results()

        if not isinstance(self.results, dict):
            raise RuntimeError("KMA menghasilkan format results yang tidak valid")

        if ("best_solution" not in self.results or "best_fitness" not in self.results):
            raise RuntimeError( "KMA results tidak memiliki best_solution ""atau best_fitness")

        best = np.asarray(
            self.results["best_solution"],
            dtype=float,
        )

        best_fit = -float(self.results["best_fitness"])

        if best.shape != (len(bounds),):
            raise RuntimeError("Dimensi best_solution tidak sesuai dengan bounds")

        if not np.all(np.isfinite(best)):
            raise RuntimeError("Best solution mengandung nilai tidak valid")

        if not np.isfinite(best_fit):
            raise RuntimeError("Best RMSE tidak valid")

        best = np.clip(best, lower, upper)

        raw_history = self.results.get("history", {})
        self.history = self._normalize_history(raw_history)

        if not self.history:
            self.history = [{
                "iteration": self.iterations,
                "best_fitness": best_fit,
                "mean_fitness": None,
            }]

        if observer is not None:
            observer(
                self.iterations,
                best.reshape(1, -1).copy(),
                np.asarray([best_fit], dtype=float),
            )

        return best, best_fit, self.history
