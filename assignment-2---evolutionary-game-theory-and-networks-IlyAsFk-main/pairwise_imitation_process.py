import egttools as egt
import math
import random
import numpy as np
from matplotlib import pyplot as plt
from time import time
from matplotlib.ticker import AutoMinorLocator


def getPayoffsOf(player1, player2, A, current_state):
    line = current_state[player1]
    col = current_state[player2]
    return A[line][col]


def random_players(Z):
    random1 = random.randint(0, Z-1)
    random2 = random.randint(0, Z-1)
    while random2 == random1:
        random2 = random.randint(0, Z-1)

    return [random1, random2]

def estimate_fitness(selected, A, population, Z):
    fitness = np.zeros(2)
    for i in range(len(selected)):
        for j in range(Z):
            if j != selected[i]: 
                playerPayoff = getPayoffsOf(selected[i], j, A, population)
                fitness[i] += playerPayoff
    return fitness / (Z-1)


def prob_imitation(beta, fitness):
    return 1 / (1 + np.exp(beta * (fitness[0] - fitness[1])))


def moran_step(population, beta, mu, Z, A):
    selected = random_players(Z)
    fitness = estimate_fitness(selected, A, population, Z)
    if np.random.rand() < mu:
        population[selected[0]] = np.random.randint(2, size=1)[0]
    else:
        if np.random.rand() < prob_imitation(beta, fitness):
            population[selected[0]] = population[selected[1]]
    return population


def estimate_stationary_distribution(nb_runs, transitory, nb_generations, beta, mu, Z, A):
    states = np.zeros(Z + 1)
    for i in range(nb_runs):
        population = np.random.randint(2, size=Z)
        for j in range(transitory):
            population = moran_step(population, beta, mu, Z, A)
        for k in range(nb_generations):
            population = moran_step(population, beta, mu, Z, A)
            nbCopycat = np.count_nonzero(population)
            states[nbCopycat] += 1
    states /= nb_runs * nb_generations
    return states


if __name__ == "__main__":
    beta = 10
    mu = 1e-3
    Z = 50
    transitory = 10**3
    nb_generations = 10**5
    nb_runs = 10
    nb_rounds = 100

    A = np.array([
        [0, 3],
        [-1, 2]
    ])
    strategies = [egt.behaviors.NormalForm.TwoActions.Defector(
    ), egt.behaviors.NormalForm.TwoActions.TFT()]
    game = egt.games.NormalFormGame(nb_rounds, A, strategies)
    payoff = game.expected_payoffs()

    states = estimate_stationary_distribution(
        nb_runs, transitory, nb_generations, beta, mu, Z, payoff)

    fix, ax = plt.subplots(figsize=(8, 5))

    ax.plot(np.arange(0, Z+1), states)
    ax.set_ylabel('stationary distribution', fontsize=15, fontweight='bold')
    ax.set_xlabel('frequency of Copycats (k)', fontsize=15, fontweight='bold')
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(axis='x', which='both', labelsize=15, width=3)
    ax.tick_params(axis='y', which='both',
                   direction='in', labelsize=15, width=3)

    for tick in ax.xaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for tick in ax.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    plt.show()
