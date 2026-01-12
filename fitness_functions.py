import numpy as np

def garden_fitness(position):
    """
    2D garden fitness function.
    Maximum fruit height is at the center (0,0).
    """
    x, y = position
    return -(x**2 + y**2) + 100


def sphere(position):
    """
    Benchmark Sphere function (maximization version).
    """
    return -np.sum(position**2)
