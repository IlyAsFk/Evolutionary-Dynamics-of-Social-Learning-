
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import egttools as egt
import networkx as nx

def simulate_evolution_on_graph(graph, beta, population_size, nb_generations, A):
    population = [0, 1, 2] * (population_size // 3)
    for _ in range(5):
        np.random.shuffle(population)
    population_next = population.copy()
    payoffs = [0 for i in range(population_size)]
    cooperation_frequency = np.zeros((nb_generations + 1,))
    detective_frequency = np.zeros((nb_generations + 1,))
    defector_frequency = np.zeros((nb_generations + 1,))
    
    for i in range(nb_generations + 1):
        defector_frequency[i] = population.count(0)
        cooperation_frequency[i] = population.count(1)
        detective_frequency[i] = population.count(2)
        # calculate payoffs
        for player in range(population_size):
            payoffs[player] = 0
            for neighbour in graph[player].keys():
                payoffs[player] += A[population[player], population[neighbour]]
        
        # update
        for i in range(population_size):
            neighbours = list(graph[i].keys())
            birth = np.random.choice(neighbours)
            if np.random.rand() < fermi(beta, payoffs[i], payoffs[birth]):
                population_next[i] = population[birth]
        population[:] = population_next[:]
    return  defector_frequency,cooperation_frequency,detective_frequency


def fermi(beta, fitness_a , fitness_b):
    fitness_diff =  fitness_a - fitness_b
    return 1./(1. + np.exp(beta*fitness_diff))

if __name__ == '__main__':
    np.random.seed(12)
    beta = 0.1
    nb_generations=10000
    Z = 900
    nb_rounds = 100
    k_mean = 4
    graph = nx.barabasi_albert_graph(Z, k_mean)
    A = np.array([
            [0, 3],
            [-1, 2]
    ])
    strategies = [egt.behaviors.NormalForm.TwoActions.Defector(),egt.behaviors.NormalForm.TwoActions.Cooperator(), egt.behaviors.NormalForm.TwoActions.Detective()]
    strategy_labels = [strategy.type().replace("NFGStrategies::", '') for strategy in strategies]
    game = egt.games.NormalFormGame(nb_rounds, A, strategies)
    payoff = game.expected_payoffs()
    frequency = simulate_evolution_on_graph(graph,beta, Z, nb_generations, payoff)
     
    colors = sns.color_palette("viridis", 3)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, color in enumerate(colors):
        ax.plot(frequency[i]/Z, color=color, lw=2)
    ax.legend(strategy_labels, frameon=False)
    ax.set_ylabel('frequency')
    ax.set_xlabel('generation')
    ax.set_xscale('log')
    sns.despine()
    plt.show()