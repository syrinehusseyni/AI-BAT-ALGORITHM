from bat_algorithm import BatAlgorithm
from fitness_functions import garden_fitness
from visualization import plot_convergence, plot_positions

def main():
    ba = BatAlgorithm(
        fitness_func=garden_fitness,
        n_bats=30,
        dim=2,
        max_iter=100
    )

    best_position, history, final_positions = ba.optimize()

    print("Best position found:", best_position)
    print("Best fitness value:", history[-1])

    plot_convergence(history)
    plot_positions(final_positions, best_position)

if __name__ == "__main__":
    main()
