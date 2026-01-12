import matplotlib.pyplot as plt

def plot_convergence(history):
    plt.figure()
    plt.plot(history)
    plt.xlabel("Iteration")
    plt.ylabel("Best Fitness")
    plt.title("Bat Algorithm Convergence")
    plt.grid(True)
    plt.savefig("results/convergence_curve.png")
    plt.show()


def plot_positions(positions, best_position):
    plt.figure()
    plt.scatter(positions[:, 0], positions[:, 1], label="Bats")
    plt.scatter(
        best_position[0],
        best_position[1],
        color="red",
        marker="*",
        s=200,
        label="Best Solution"
    )
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Bat Positions in 2D Garden")
    plt.legend()
    plt.grid(True)
    plt.savefig("results/bat_positions.png")
    plt.show()
