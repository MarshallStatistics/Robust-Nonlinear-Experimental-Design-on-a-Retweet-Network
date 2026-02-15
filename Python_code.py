
# Imported Libraries

from joblib import Parallel, delayed  # These are used throughout to parallelise code where appropriate,
                                      # particularly for the pseudo-Bayesian methods.
                                        
import numpy as np

import torch # PyTorch, used to perform tensor operations on the adjacency and information matrces, particularly
             # useful when working with pseduo-Bayeisan methods.

import networkx as nx # For creating the network and extracting network properties (such as adjacency matrix)

import matplotlib.pyplot as plt # For plotting 

from scipy.stats import f    # Used for the linear confidence regions. 

from scipy.optimize import minimize  # method used for the profile loglikelihood regions

from scipy.stats import chi2    # Used for the profile loglikelihood confidence regions

import math

import os                                   # This is a workaround for an error thrown by Python when two
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE" # Open MP libraries are loaded simultaneoulsly. I am using PyTorch
                                            # here, whlst NumPy has its won MP library causing a conflict.
                                                  
from matplotlib.patches import Patch
                                       

def initialise_graph():
    '''
    Imports the X/Twitter graph into Python by reading a .mtx file. Obtained from:
    https://statml.com/rt-retweet.php
    -------
    Returns:
        G : nx.Graph object.

    '''
    G = nx.Graph()
    with open("C:/Users/blam9/Documents/GitHub/PhD_Scrap_Book/rt-retweet.mtx") as f:
        for line in f:
            if line.startswith('%') or line.strip() == '':
                continue
            parts = line.strip().split()
            if len(parts) == 2:
                u, v = map(int, parts)
                G.add_edge(u, v)
    return G

class XTwitterNetworkExpDesign:
    '''
    This class contains methods to plot all figures seen in the associated paper.
    It allows for assigning optimal two-treatment designs to the X/Twitter network under
    non-linear (POW-DEG) and linear (LNEM) models.
    '''
    
    def __init__(self):     
        '''
        Initialises the object for the class XTwitterNetworkExpDesign.
        
        Attributes
        ----------
        graph : networkx.Graph
            The underlying X/Twitter network.
        
        n_nodes : int
            Number of nodes in the network.
        
        adjacency_matrix : torch.sparse_coo_tensor
            Sparse adjacency matrix used for computing exposures and
            information matrices.
        
        treatment : ndarray of shape (n_nodes,)
            Initial random binary treatment assignment (0/1).
        
        lam : float
            Nonlinear social influence parameter for the POW‑DEG model.
        
        gamma_0 : float
            Effect of exposure from neighbours allocated Treatment 0.
        
        gamma_1 : float
            Effect of exposure from neighbours allocated Treatment 1.
        '''
        self.graph = initialise_graph()
        self.n_nodes = self.graph.number_of_nodes()

        # This block turns the adjacency matrix of the X/Twitter network into
        # a sparse matrix to allow for faster computation and manipulation.
        A = nx.adjacency_matrix(self.graph)
        A_coo = A.tocoo()
        indices = np.vstack((A_coo.row, A_coo.col))
        indices = torch.as_tensor(indices, dtype=torch.long)
        values = torch.as_tensor(A_coo.data, dtype=torch.float32)
        self.adjacency_matrix = torch.sparse_coo_tensor(indices, values, (self.n_nodes, self.n_nodes))
        
        
        # Initial treatment is a random balanced design
        self.treatment = np.random.randint(0, 2, self.n_nodes)
        
        # parameters for the model -- used when necessary
        self.lam = 0.5
        self.gamma_0 = -0.4
        self.gamma_1 = 0.6
                
    def plot_network(self, save_image_as = 999):
        '''
        Method to plot the imported network, using a Kamada-Kawai layout. Colours and labelling as follows:
        - Nodes without an assignment are shaed light green (#90EE90). 
        - Nodes assigned Treatment 0 are shaded light coral/warm pink (#ff6682) and have a 0 subscripted 
          in their node label.
        - Nodes assigned Treatment 1 are shaded pale mint/cyan (#ccfff6) and have a 1 subscripted 
          in their node label
        The method ends by saving the network as a .png file: default name is 'network_example_twitter_999.png'

        Parameters
        ----------
        save_image_as : integer OR string, optional (default = 999)
            A suffix for the saved network image file name.

        Returns
        -------
        An image of the imported network, saved as a .png format.

        '''
        
        assert isinstance(save_image_as, (int, str, float)), 'The save_image_as variable must be either string, integer, or float.'
    
        nodes = list(self.graph.nodes)
        plt.figure(figsize=(10, 9))
        
        # Assigning a layout ready for plotting
        pos = nx.kamada_kawai_layout(self.graph)

        if len(self.treatment) == 0: # plot version of graph that does not have a treatment assigned.
            nx.draw(self.graph, pos, with_labels=True, node_color='lightgreen', node_size=575, edge_color='black', edgecolors='black', linewidths=1)

        else: # plot version of the graph that DOES have a treatment assigned.
            parent_labels = {
                nodes[i]: f"{nodes[i]}$_{{{self.treatment[i]}}}$"
                for i in range(len(nodes))
            }
               
            parent_node_colours = ['#ff6682' if self.treatment[i] == 0 else '#ccfff6' for i in range(len(nodes))]
            nx.draw(self.graph, pos, with_labels=True, labels=parent_labels, node_color=parent_node_colours, node_size=575, edgecolors='black', linewidths=1)
        
        # Save figure and then show figure
        plt.savefig(f'network_example_twitter_{save_image_as}.png', bbox_inches='tight', transparent=True)
        plt.show()

    def _construct_info_matrix(self, treatment, adjacency_matrix=None, is_linear=False):
        '''
        Constructs the Fisher information matrix for the provided 'treatment'.
        
        This method builds the information matrix I = (X^TX) using:
            - an intercept term
            - the treatment indicator
            - exposure to untreated neighbours
            - exposure to treated neighbours
    
        The output depends on the network structure and the treatment allocation.
    
        Parameters
        ----------
        treatment : array-like of shape (n,)
            Binary treatment assignment for each unit (0 or 1).
    
        adjacency_matrix : sparse matrix or None, optional
            Network adjacency matrix. If None, the method assumes the adjacency 
            matrix of the imported X/Twitter network. Expected to be a sparse matrix for computational
            speed. Different adjacency matrices are permitted so as to 'test' different network structures
            without altering the attributes of the class.
    
        is_linear : bool, optional (default=False)
            If True, constructs the information matrix under the linear network effects
            model. If False, uses the nonlinear POW-DEG model.
    
        Returns
        -------
        info_matrix : sparse matrix
            The Fisher information matrix XᵀX for the specified treatment and
            network structure. Returned in sparse form to avoid unnecessary
            memory usage.
        '''
        
        assert (
            isinstance(treatment, np.ndarray)
            and treatment.shape == (96,)
            and np.isin(treatment, [0, 1]).all()
        ), "Treatment must be a binary vector of shape (96,)"
        assert (
            adjacency_matrix is None
            or adjacency_matrix.shape == (96, 96)
        ), "adjacency_matrix must be a 96×96 matrix (or sparse array of that size) or None"
        assert is_linear in (True, False, "linear_POW_DEG"), 'is_linear must be True, False, or "linear_POW_DEG"'       
        
        if adjacency_matrix is None:
            adjacency_matrix = self.adjacency_matrix

        u_1 = torch.tensor(treatment, dtype=torch.float32)
        u_0 = 1 - u_1

        Au0 = torch.sparse.mm(adjacency_matrix, u_0.unsqueeze(1)).squeeze(1)
        Au1 = torch.sparse.mm(adjacency_matrix, u_1.unsqueeze(1)).squeeze(1)

        Au0_safe = torch.where(Au0 == 0, torch.tensor(1e-10), Au0)
        Au1_safe = torch.where(Au1 == 0, torch.tensor(1e-10), Au1)
        
        if is_linear is False:      # Use the POW-DEG model

            L = self.gamma_0 * Au0_safe**self.lam * torch.log(Au0_safe) + \
                self.gamma_1 * Au1_safe**self.lam * torch.log(Au1_safe)
    
            a = torch.sum(Au0**self.lam)
            b = torch.sum(Au1**self.lam)
            c = torch.sum(u_0 * (Au0**self.lam))
            d = torch.sum(u_0 * (Au1**self.lam))
            e = torch.sum(Au0**(2*self.lam))
            f = torch.sum((Au0**self.lam)*(Au1**self.lam))
            g = torch.sum(Au1**(2*self.lam))
            h = torch.sum(L)
            i = torch.sum(u_0 * L)
            j = torch.sum((Au0**self.lam)*L)
            k = torch.sum((Au1**self.lam)*L)
            L_sq = torch.sum(L**2)
    
            n = self.n_nodes
            n0 = torch.sum(u_0)
    
            M = torch.tensor([
                [n, n0, a, b, h],
                [n0, n0, c, d, i],
                [a, c, e, f, j],
                [b, d, f, g, k],
                [h, i, j, k, L_sq]
            ], dtype=torch.float32)
            
        elif is_linear == "linear_POW_DEG":
            a = torch.sum(Au0**self.lam)
            b = torch.sum(Au1**self.lam)
            c = torch.sum(u_0 * (Au0**self.lam))
            d = torch.sum(u_0 * (Au1**self.lam))
            e = torch.sum(Au0**(2*self.lam))
            f = torch.sum((Au0**self.lam)*(Au1**self.lam))
            g = torch.sum(Au1**(2*self.lam))
    
            n = self.n_nodes
            n0 = torch.sum(u_0)
    
            M = torch.tensor([
                [n, n0, a, b],
                [n0, n0, c, d],
                [a, c, e, f],
                [b, d, f, g],
            ], dtype=torch.float32)
            
            
        elif is_linear is True:      # Use Linear Network Effects Model
            
            a = torch.sum(Au0)
            b = torch.sum(Au1)
            c = torch.sum(u_0 * (Au0))
            d = torch.sum(u_0 * (Au1))
            e = torch.sum(Au0**(2))
            f = torch.sum((Au0)*(Au1))
            g = torch.sum(Au1**(2))

    
            n = self.n_nodes
            n0 = torch.sum(u_0)
    
            M = torch.tensor([
                [n, n0, a, b],
                [n0, n0, c, d],
                [a, c, e, f],
                [b, d, f, g],
            ], dtype=torch.float32)
            
        return M

    def _calculate_phi(self, treatment, which_phi=1, adjacency_matrix=None, is_linear = False):
        '''
        Calculates either \phi_1 or \phi_2 based on the value of which_phi

        Parameters
        ----------
        treatment : array-like of shape (n,)
            Binary treatment assignment for each unit (0 or 1).
            
        which_phi : {1, 2}, optional (default=1)
            This is an integer-like variable, either 1 or 2, to inform the method whether to compute
            phi_1 or phi_2 optimality criterion based on the information matrix.
            
        adjacency_matrix : sparse matrix or None, optional
            Network adjacency matrix. If None, the method assumes the adjacency 
            matrix of the imported X/Twitter network. Expected to be a sparse matrix for computational
            speed. Different adjacency matrices are permitted so as to 'test' different network structures
            without altering the attributes of the class.   
            
        is_linear : bool, optional (default=False)
            If True, constructs the information matrix under the linear network effects
            model. If False, uses the nonlinear POW-DEG model.

        Returns
        -------
        phi_value : float
            Returns the phi_value (related to the experimental design optimality criterion)
            - phi_1 is I[2, 2] and
            - phi_2 is I[3, 3] + I[4, 4] - I[3, 4] - I[4, 3],
            where I is the information matrix.
        '''
        assert (
            isinstance(treatment, np.ndarray)
            and treatment.shape == (96,)
            and np.isin(treatment, [0, 1]).all()
        ), "Treatment must be a binary vector of shape (96,)"
        assert which_phi in (1, 2), "which_phi must be either 1 or 2"
        assert (
            adjacency_matrix is None
            or adjacency_matrix.shape == (96, 96)
        ), "adjacency_matrix must be a 96×96 matrix (or sparse array of that size) or None"
        assert is_linear in (True, False, "linear_POW_DEG"), 'is_linear must be True, False, or "linear_POW_DEG"'
        
        # Construct sparse information matrix
        I = self._construct_info_matrix(treatment, adjacency_matrix, is_linear = is_linear)
    
        # Cholesky factorization (sparse if I is sparse)
        # Lower-triangular factor L such that I = L Lᵀ
        L = torch.linalg.cholesky(I)
    
        # Solve only the needed columns
        if which_phi == 1:
            # Solve I * x = e₁   (x = column 1 of I^{-1})
            e = torch.zeros(I.shape[0], dtype=I.dtype, device=I.device)
            e[1] = 1
            x = torch.cholesky_solve(e.unsqueeze(1), L).squeeze()
            return x[1].item()
    
        elif which_phi == 2:
            # Solve I * X = [e₂, e₃]  (we need two columns)
            E = torch.zeros(I.shape[0], 2, dtype=I.dtype, device=I.device)
            E[2, 0] = 1
            E[3, 1] = 1
            X = torch.cholesky_solve(E, L)
    
            a = X[2, 0].item()  # I^{-1}[2,2]
            b = X[3, 1].item()  # I^{-1}[3,3]
            c = X[2, 1].item()  # I^{-1}[2,3]
            d = X[3, 0].item()  # I^{-1}[3,2]
    
            return a + b - c - d
    
        else:
            raise ValueError("which_phi must be 1 or 2")

    def genetic_optimisation_algorithm(
        self,
        which_phi=1,
        adjacency_matrix=None,
        pop_size=100,
        generations=80,
        elitism=2,
        mutation_rate=0.02,
        restart_rounds=5,        # multi-start parameter
        ls_top_k=4,              # how many individuals get local search
        n_jobs=-1,
        is_linear=False
    ):
        '''
        Calculates either \phi_1 or \phi_2-optimal design based on the value of which_phi. 
        Step-by-step algorithm below:
        	1) Generate initial population:
                Randomly generate $n$ candidate designs. This will form the initial generation.
            2) Design evaluation:
                Evaluate each design in the generation using the chosen optimality criterion 
                ($\phi_1$-, $\phi_2$- optimality) and rank designs based on optimality.
            3) Local improvement:
                Choose the top $k$ designs and apply coordinate exchange to each design in order to 
                locally improve optimality.
            4) Crossover and mutation:
                By taking the top half of the population as parents, generate new designs using uniform 
                crossover, whereby each child design randomly inherits a treatment from either parent for 
                each unit. Mutation occurs every $N$-th generation to avoid stagnation.
            5) Continue to form next generation:
                Repeat crossover and mutation until the population size reaches $n$. The resulting designs 
                form the next generation.
            6) Termination:
                Repeat the process (from Step 2) until a chosen number of repetitions has been reached. 
                Return the optimal design across all repetitions.

        Parameters
        ----------
        which_phi : {1, 2}, optional (default=1)
            This is an integer-like variable, either 1 or 2, to inform the method whether to compute
            phi_1 or phi_2 optimality criterion based on the information matrix.
            
        adjacency_matrix : sparse matrix or None, optional
            Network adjacency matrix. If None, the method assumes the adjacency 
            matrix of the imported X/Twitter network. Expected to be a sparse matrix for computational
            speed. Different adjacency matrices are permitted so as to 'test' different network structures
            without altering the attributes of the class.
            
        pop_size: integer, optional (default = 100)
            Determines the population size for each generation within the genetic algorithm.
        
        generations: integer, optional (default = 80)
            Determines the number of generations computed until the algorithm terminates.
            
        elitism: integer, optional (default = 2)
            The number of individuals to carry forward into the next generation and become
            parent designs for the new generation - untouched by local search.
        
        mutation_rate: float, optional (default = 0.02)
            The rate at which mutation can occur within a generation. Kept minimal but non-zero
            to ensure that the algorithm does not settle at a local minimum. 
            
        restart_rounds: integer, optional (default = 5)
            The number of times the main design-searching algorithm restarts. Each restart contains 
            the number of generations given by the variable 'generations'. Optimal designs are saved 
            over generations, so increasing the number of generations may lead to a better result.
            
        ls_top_k: float, optional (default = 4)
            The top percentage of the current population to be optimised via local search, and put
            into the new generation.
            
        n_jobs: integer, optional (default = -1)
            A parameter utilised in Joblib Parallel to inform the method how many iterations (jobs) of the
            specified function should be ran in parallel. The default is -1, which tells Joblib to
            run all possible iterations in parallel simultaneously.
            
        is_linear : bool, optional (default=False)
            If True, constructs an optimal design using the information matrix under the linear 
            network effects model. If False, uses that of the nonlinear POW-DEG model. 

        Returns
        -------
        Assigns a phi_1- (or phi_2)-optimal design to self.treatment
        Returns the phi score for this phi_1- (or phi_2)-optimal design
        '''
        
        assert which_phi in (1, 2), "which_phi must be either 1 or 2"
        assert (
            adjacency_matrix is None
            or adjacency_matrix.shape == (96, 96)
        ), "adjacency_matrix must be a 96×96 matrix (or sparse array of that size) or None"
        assert isinstance(pop_size, int) and pop_size > 0, "pop_size must be a positive integer"
        assert isinstance(generations, int) and generations > 0, "generations must be a positive integer"     
        assert isinstance(elitism, int) and elitism >= 0, "elitism must be a non‑negative integer"      
        assert isinstance(mutation_rate, float) and 0 <= mutation_rate <= 1, "mutation_rate must be a float between 0 and 1"       
        assert isinstance(restart_rounds, int) and restart_rounds >= 0, "restart_rounds must be a non‑negative integer"       
        assert isinstance(ls_top_k, int) and ls_top_k >= 0, "ls_top_k must be a non‑negative integer"      
        assert isinstance(n_jobs, int), "n_jobs must be an integer"      
        assert is_linear in (True, False, "linear_POW_DEG"), 'is_linear must be True, False, or "linear_POW_DEG"'

    
        if adjacency_matrix is None:
            adjacency_matrix = self.adjacency_matrix
    
        n = self.n_nodes
        
        # This is a helper function to calculate a better design using cooridnate exhange and simulated
        # annealing
        def SA_local_search(treatment, which_phi, adjacency_matrix, is_linear = is_linear):
            '''
            The local search algorithm to find a better design with respect to \phi_1- or 
            \phi_2-optimality, utilising simulated annealing so that the search does not fall
            into a local minimum.
            
            Parameters
            ----------
            treatment : array-like of shape (n,)
                Binary treatment assignment for each unit (0 or 1).
                
            which_phi : {1, 2}, optional (default=1)
                This is an integer-like variable, either 1 or 2, to inform the method whether to compute
                phi_1 or phi_2 optimality criterion based on the information matrix.
                
            adjacency_matrix : sparse matrix or None, optional
                Network adjacency matrix. If None, the method assumes the adjacency 
                matrix of the imported X/Twitter network. Expected to be a sparse matrix for computational
                speed. Different adjacency matrices are permitted so as to 'test' different network structures
                without altering the attributes of the class.   
                
            is_linear : bool, optional (default=False)
                If True, constructs the information matrix under the linear network effects
                model. If False, uses the nonlinear POW-DEG model.

            Returns
            -------
            treatment : array-like of shape (n,)
                A 'better' design with respect to \phi_1- or \phi_2-optimality.

            phi_value : float
                    Returns the phi_value (related to the experimental design optimality criterion)
                    - phi_1 is I[2, 2] and
                    - phi_2 is I[3, 3] + I[4, 4] - I[3, 4] - I[4, 3],
                    where I is the information matrix.
            '''

            treatment = treatment.copy()
            phi_value = self._calculate_phi(treatment, which_phi, adjacency_matrix, is_linear = is_linear)
    
            T = 0.1 * phi_value             # initial temperature
            T_min = 1e-6
            alpha = 0.97              # cooling rate
            max_iters = 200
    
            for step in range(max_iters):
                # pick a random bit to flip
                j = np.random.randint(0, n)
                treatment_new = treatment.copy()
                treatment_new[j] ^= 1
                
                phi_new = self._calculate_phi(treatment_new, which_phi, adjacency_matrix, is_linear = is_linear)
                
                dphi = phi_new - phi_value
    
                # Metropolis acceptance
                if dphi < 0 or np.random.rand() < math.exp(-dphi / T):
                    treatment = treatment_new
                    phi_value = phi_new
    
                T *= alpha
                if T < T_min:
                    break
    
            return treatment, phi_value
    
        # This is a helper function to calculate the optimality of a population of designs in parallel
        def evaluate_population(pop, is_linear = False):
            '''
            Method to evaluate the optimality of multiple designs in parallel. 

            Parameters
            ----------
            pop : array-like of shape (pop_size, n)
                An array to store all the designs from the population.
                
            is_linear : bool, optional (default=False)
                If True, constructs the information matrix under the linear network effects
                model. If False, uses the nonlinear POW-DEG model.

            Returns
            -------
            Array-like of shape (, pop_size) containing optimality values for all designs in the
            population

            '''
            return Parallel(n_jobs=n_jobs)(
                delayed(self._calculate_phi)(treatment, which_phi, adjacency_matrix, is_linear = is_linear)
                for treatment in pop
            )
        
        # Store values for the "best" phi and its corresponding design (treatment)
        # across all restarts.
        global_best_phi = float("inf")  
        global_best_design = None
    
    
        # Begin by for looping over number of restarts (specified by user or 5 by default).
        for restart in range(restart_rounds):
            print(f"\n Restart {restart+1}/{restart_rounds}")
    
            # Initial random population
            population = [np.random.randint(0, 2, n) for _ in range(pop_size)]
    
            # Main genetic algorithm loop below...
            for gen in range(generations):
    
                # A) Calculate optimality of the entire population simultaneously
                #    using the 'evaluate_population' helper method defined above.
                fitness = evaluate_population(population, is_linear = is_linear)
    
                # B) Sort by fitness, identifying the smallest phi value out of the
                #    evaluated population.
                order = np.argsort(fitness)
                population = [population[i] for i in order]
                fitness = [fitness[i] for i in order]
                best_phi = fitness[0]
                
                
                # Print the "best" phi found in that generation to let the user know
                # that the algorithm is running...
                print(fr"Restart {restart+1} - Gen {gen+1}/{generations} - $\phi_{which_phi}$ = {best_phi:.6f}")
    
                # C) Keep the global "best" phi (and its corresponding design) stored for
                #    future use over subsequent restarts
                if best_phi < global_best_phi:
                    global_best_phi = best_phi
                    global_best_design = population[0].copy()
    
                # D) Store subset of best (elite) designs. Caridnality of the set
                #    depends on the user-inputted 'elitism' variable.
                new_pop = population[:elitism]
    
                # E) Take top k designs and perform a local coordinate exchange search on them
                #    to improve their optimality. User-inputted variable 'ls_top_k' indicates the
                #    proportion of the current population that is inputted into the previously
                #    defined 'SA_local_search method'.
                ls_candidates = population[:ls_top_k]
                ls_results = Parallel(n_jobs=n_jobs)(
                    delayed(SA_local_search)(ind, which_phi, adjacency_matrix, is_linear = is_linear)
                    for ind in ls_candidates
                )
                for ind_new, phi_new in ls_results:     # Add these improved top k% designs to the new
                    new_pop.append(ind_new)             # generation.
    
                # F) The remainder of the population is filled by genetic crossover with the parent
                #    designs. Parent designs are the top elite designs and the new top k% improved
                #    designs. Mutation occurs at the given 'mutation rate' which mutates the child
                #    designs to add diversity to the new population.
                while len(new_pop) < pop_size:
    
                    # Select two parents from the top-optimal half of the population 
                    i1, i2 = np.random.randint(0, pop_size//2, size=2)
                    p1, p2 = population[i1], population[i2]
    
                    # Uniform crossover - mask dictates which 'gene' is obtained from thich parent.
                    mask = np.random.rand(n) < 0.5
                    child = np.where(mask, p1, p2).copy()
    
                    # Mutation occurs in child to attain diversity, with a boost occuring every tenth
                    # generation
                    mut = mutation_rate
                    if gen % 10 == 0:
                        mut = 0.05  # burst mutation every 10 generations
                    flips = np.random.rand(n) < mut
                    child[flips] ^= 1
    
                    new_pop.append(child)
    
                
                # G) New random designs are added in to account for 5% of the population
                #    in order to further add diversity to the 'gene pool'.
                diversity_count = int(0.05 * pop_size)
                for _ in range(diversity_count):
                    new_pop[np.random.randint(0, pop_size)] = np.random.randint(0, 2, n)
    
                # New population is assigned to the 'population' variable, ready for 
                # the new iteration of the generation for loop.
                population = new_pop
    
    
        # Once all generations of all specified restarts have elapsed, the global best
        # phi (and its corresponding design) are returned to the user.
        self.treatment = global_best_design.copy()
        print(f"global best phi is {global_best_phi}")
        return global_best_phi

    def calculate_phi_1_or_2(self, treatment, which_phi=1, adjacency_matrix=None, is_linear = False):
        assert (
            isinstance(treatment, np.ndarray)
            and treatment.shape == (96,)
            and np.isin(treatment, [0, 1]).all()
        ), "Treatment must be a binary vector of shape (96,)"
        assert which_phi in (1, 2), "which_phi must be either 1 or 2"
        assert (
            adjacency_matrix is None
            or adjacency_matrix.shape == (96, 96)
        ), "adjacency_matrix must be a 96×96 matrix (or sparse array of that size) or None"
        assert is_linear in (True, False, "linear_POW_DEG"), 'is_linear must be True, False, or "linear_POW_DEG"'       
        
        I = self._construct_info_matrix(treatment, adjacency_matrix, is_linear = is_linear)
        I_inv = torch.linalg.inv(I)

        if which_phi == 1:
            return I_inv[1, 1].item()
        elif which_phi == 2:
            return (I_inv[2, 2] + I_inv[3, 3] - I_inv[2, 3] - I_inv[3, 2]).item()
        else:
            raise ValueError("which_phi must be 1 or 2")

    def phi_1_or_2_optimise_design(self, which_phi=1, adjacency_matrix=None, n_designs=100, n_jobs=-1, is_linear = False):

        assert which_phi in (1, 2), "which_phi must be either 1 or 2"
        assert (
            adjacency_matrix is None
            or adjacency_matrix.shape == (96, 96)
        ), "adjacency_matrix must be a 96×96 matrix (or sparse array of that size) or None"
        assert isinstance(n_designs, int) and n_designs > 0, "n_designs must be a positive integer"
        assert isinstance(n_jobs, int), "n_jobs must be an integer"      
        assert is_linear in (True, False, "linear_POW_DEG"), 'is_linear must be True, False, or "linear_POW_DEG"'

        if adjacency_matrix is None:
            adjacency_matrix = self.adjacency_matrix

        designs = [np.random.randint(0, 2, self.n_nodes) for _ in range(n_designs)]

        results = Parallel(n_jobs=n_jobs, backend='loky')(
            delayed(self.calculate_phi_1_or_2)(design, which_phi, is_linear = is_linear)
            for design in designs
        )

        best_idx = np.argmin(results)
        best_phi = results[best_idx]
        best_design = designs[best_idx]

        self.treatment = best_design.copy()
        return best_phi

    def _single_misspec_network(self, adj_dense, lam, p, phi_max, which_phi, gamma_0, gamma_1, seed, is_linear="linear_POW_DEG"):
        '''
        This is a method to be later parallelised in 'edge_misspecification_analysis_parallel'

        Parameters
        ----------
            
        adj_dense : sparse matrix
            Network adjacency matrix. Different adjacency matrices are permitted to allow for testing
            of misspecified versions of the imported network.

        treatment : array-like of shape (n,)
            Binary treatment assignment for each unit (0 or 1).
            
        lam : float
            Nonlinear social influence parameter for the POW‑DEG model.
        
        p : float
            The misspecification probability to determine network rewiring. For each edge (and potential 
            edge), the edge (or potential edge) is removed (or added) with probability p.
            
        phi_max : float
            This is the optimal phi value using the original network. To be used to return an efficiency
            (i.e., phi_max/phi) rather than just the optimality (phi).
            
        which_phi : {1, 2}
            This is an integer-like variable, either 1 or 2, to inform the method whether to compute
            phi_1 or phi_2 optimality criterion based on the information matrix.
        
        gamma_0 : float
            Effect of exposure from neighbours allocated Treatment 0.
        
        gamma_1 : float
            Effect of exposure from neighbours allocated Treatment 1.
            
        seed : int
            Sets the seed for each misspecification. This allows for reproducibility across all 
            network misspecification probabilities, p.

        Returns
        -------
        float
            Efficiency, defined as the quotient of (a) and (b), where:
            (a) Optimality of the design optimised using the true network
            (b) Optimality of the design optimised using the misspecified network applied 
                to the true network
        '''
        
        assert isinstance(lam, float), "lam must be a float (nonlinear social influence parameter)"
        assert isinstance(p, float) and 0 <= p <= 1, "p must be a float between 0 and 1 (rewiring probability)"
        assert isinstance(phi_max, float) and phi_max > 0, "phi_max must be a positive float"
        assert which_phi in (1, 2), "which_phi must be either 1 or 2"
        assert isinstance(gamma_0, float), "gamma_0 must be a float (effect of exposure from neighbours with Treatment 0)"
        assert isinstance(gamma_1, float), "gamma_1 must be a float (effect of exposure from neighbours with Treatment 1)"
        assert isinstance(seed, int) and seed >= 0, "seed must be a non‑negative integer"
        
        # Set seeds for both NumPy and PyTorch methods
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Creating the misspecified adjacency matrix using PyTorch's upper triangular
        # matrix to create a boolean mask of edges to flip. Then, applying that mask
        # to the adjacency matrix to misspecify the imported network. 
        n_nodes = adj_dense.shape[0]
        mask_upper = torch.triu(torch.rand((n_nodes, n_nodes)) <= p, diagonal=1)
        misspecified_adj = adj_dense.clone()
        misspecified_adj[mask_upper] = 1 - misspecified_adj[mask_upper]
        # Since we only misspecified the upper triangular part of the adjacency matrix,
        # we must make sure that the rest of the adjacency matrix is 'filled in'
        # (using torch.maximum to ensure that symmetry is preserved).
        misspecified_adj = torch.maximum(misspecified_adj, misspecified_adj.T) 
        
    
        # Create a new class object to ensure that 'self' is not being altered.
        new_instance = XTwitterNetworkExpDesign()
        new_instance.adjacency_matrix = misspecified_adj.to_sparse()
        new_instance.lam = lam
        new_instance.gamma_0 = gamma_0
        new_instance.gamma_1 = gamma_1
        new_instance.treatment = np.random.randint(0,2,96)
        
        new_instance.phi_1_or_2_optimise_design(which_phi, new_instance.adjacency_matrix, n_designs=10000, is_linear = "linear_POW_DEG")
        phi_opt = new_instance.calculate_phi_1_or_2(new_instance.treatment, which_phi, self.adjacency_matrix, is_linear="linear_POW_DEG")
        
        return phi_max / phi_opt


    def edge_misspecification_analysis_parallel(self, n_seeds=50):
        '''
        Tests to see how robust $\phi_1$ and $\phi_2$-optimal designs on the intiniscally-linear POW-DEG model
        are to network misspecification, by parallelising the above '_single_misspec_network' method.
        
        For each misspecification, p, we generate 'n_seeds' misspecified adjacency matrices by removing edges 
        (or adding a potential edges) with probability p, find optimal designs for each misspecified network
        and then calculate the optimality of these "optimal" designs with respect to the true, original imported
        network. Efficiencies are calculated by dividing (a) by (b), where: (a) is the optimality of the design 
        optimised using the true network; and (b) is the optimality of the design optimised using the misspecified 
        network applied to the true network.
        
        Boxplots of these efficiencies for increasingly misspecified networks are arranged in ascending 
        misspecification probability order. Each pre-determined value of lambda has its own boxplot
        to compare across lambda values.
        
        Parameters
        ----------
        n_seeds: integer, optional (default=50)
            The number of seeds to cycle through, corresponding to the number of misspecified versions of the 
            imported network for each misspecification probability p.
        
        Returns
        -------
        Boxplots of efficiencies for increasingly misspecified networks arranged in ascending 
        misspecification probability order. Efficiencies are defined as the quotient of (a) and (b), where:
         (a) Optimality of the design optimised using the true network
         (b) Optimality of the design optimised using the misspecified network applied 
             to the true network
        Each pre-determined value of lambda has its own boxplot to compare across lambda values.       
        '''
        
        assert isinstance(n_seeds, int) and n_seeds >= 0, "n_seeds must be a non‑negative integer"
       
    
        # arrays of lambda values and misspecification probabilities
        lambda_values = np.array([0.4, 0.6, 0.8, 1.0])
        misspec_probs = np.array([0.01, 0.05, 0.1, 0.2, 0.3])
        
        # fixing point priors for the POW-DEG model information matrix
        adj_dense = self.adjacency_matrix.to_dense()
        gamma_0, gamma_1 = self.gamma_0, self.gamma_1
    
        # Dictionary to store phi_1 and phi_2 efficiencies for misspecifications
        phi_optimalities = {1: {}, 2: {}}
    
        # --- Compute baseline optimal phi PER (which_phi, lambda) and store the design
        phi_max = {}   # Dictionary to store phi efficiencies key: (which_phi, lamb) -> phi efficiency
        baseline_designs = {}  # Dictionary to store designs key: (which_phi, lamb) -> design
        for lamb in lambda_values:
            self.lam = float(lamb)
            for which_phi in [1, 2]:
                # find optimal design on the TRUE graph for this lambda
                self.genetic_optimisation_algorithm(which_phi=which_phi, adjacency_matrix=self.adjacency_matrix, restart_rounds=1, generations=40)
                phi_val = self.calculate_phi_1_or_2(self.treatment, which_phi, adjacency_matrix=self.adjacency_matrix, is_linear = "linear_POW_DEG")
                phi_max[(which_phi, float(lamb))] = float(phi_val)
                baseline_designs[(which_phi, float(lamb))] = self.treatment.copy()
                print(f"Baseline φ{which_phi} (λ={lamb}): {phi_val:.6f}")
    
        # For each lambda and p, parallelise '_single_misspec_network' to compute efficiencies for all misspecifications (seeds)
        for lamb in lambda_values:
            print(f"\n>>> λ = {lamb}")
            for p in misspec_probs:
                for which_phi in [1, 2]:
                    phi_max_local = phi_max[(which_phi, float(lamb))]
                    results = Parallel(n_jobs=-1, backend='loky')(
                        delayed(self._single_misspec_network)(
                            adj_dense, float(lamb), float(p), phi_max_local,
                            which_phi, gamma_0, gamma_1, seed, is_linear = "linear_POW_DEG"
                        ) for seed in range(n_seeds)
                    )
                    results = np.array(results, dtype=float)
                    phi_optimalities[which_phi][(p, float(lamb))] = results
                    print(f"  φ{which_phi}, p={p:.3f} → mean eff={results.mean():.4f}, std={results.std():.4f}")
    
        # PLotting
        fig, axes = plt.subplots(2, 4, figsize=(16, 5), sharey=False)
        axes = axes.flatten()
    
        for idx, lamb in enumerate(lambda_values):
            ax1 = axes[idx]
            data1 = [phi_optimalities[1][(p, float(lamb))] for p in misspec_probs]
            ax1.boxplot(data1, patch_artist=True)
            ax1.set_xticklabels(misspec_probs, rotation=45)
            ax1.set_title(f'φ₁: λ={lamb}')
            ax1.set_xlabel('p')
            ax1.grid(True)
            if idx == 0:
                ax1.set_ylabel('φ₁-efficiency (φ_true / φ_misspec)')
    
            ax2 = axes[idx + 4]
            data2 = [phi_optimalities[2][(p, float(lamb))] for p in misspec_probs]
            ax2.boxplot(data2, patch_artist=True)
            ax2.set_xticklabels(misspec_probs, rotation=45)
            ax2.set_title(f'φ₂: λ={lamb}')
            ax2.set_xlabel('p')
            ax2.grid(True)
            if idx == 0:
                ax2.set_ylabel('φ₂-efficiency (φ_true / φ_misspec)')
    
        plt.tight_layout()
        plt.show()
        
    def plot_profile_nonlinear_loglike_conf_region(
        self,
        sigma_squared=0.1,
        which_phi=1
    ):
        """
        Plots pairwise profile log likelihood confidence regions for the parameters of the POW-DEG model (\mu,
        \tau_0, \gamma_0, \gamma_1, \lambda) arranged in a scatterplot matrix layout.
        
        Parameters
        ----------
        sigma_squared : float, optional (default = 0.1)
            The known variance to be used when generating data and forming the profile loglikelihood 
            confidence interval.
        
        which_phi : {1, 2, 'd'}, optional (default=1)
            This is an integer-like variable, either 1 or 2, to inform the method whether to compute
            phi_1 or phi_2 optimality criterion based on the information matrix.
            
        Returns
        -------
        Pairwise parameter estimate 95%-confidence regions for the model parameters defined in the POW-DEG model,
        arranged in a scatterplot matrix layout.
        
        """
        assert isinstance(sigma_squared, float) and sigma_squared > 0, "sigma_squared must be a positive float"
        assert which_phi in (1, 2, "d"), "which_phi must be 1, 2, or 'd'"
        
        # A) We first generate the optimal design (either \phi_1, \phi_2 or D-opt) 
        #    and the balanced design
        np.random.seed(getattr(self, "seed", 123))
        
        # optimal design
        if which_phi in [1, 2, 'd']:
            self.genetic_optimisation_algorithm(which_phi = which_phi)
            treatment_opt = self.treatment.copy()
        else:
            raise ValueError("which_phi must be 1, 2, or 'd'")
    
        # balanced design
        treatment_bal = np.array([0, 1] * (self.n_nodes // 2))
        
        
    
        # B) Establish graph and helper functions to calculate
        #    s_0^{\lambda} and s_1^{\lambda} quickly
        N = self.n_nodes
        A = self.adjacency_matrix.to_dense().numpy()
    
    
        def compute_x(A, u0, u1, lam):
            s0 = A @ u0
            s1 = A @ u1
            return s0**lam, s1**lam
    
        
        # C) assign true values and simulate data using both balanced
        #    design and optimal design.
        
        mu0 = 0.0
        tau0 = 1.2
        gamma0_0 = self.gamma_0
        gamma1_0 = self.gamma_1
        lambda_0 = self.lam
        
        beta_true=(mu0, tau0, gamma0_0, gamma1_0, lambda_0)
    
        u0 = 1 - treatment_opt
        u1 = treatment_opt
    
        x0, x1 = compute_x(A, u0, u1, lambda_0)
        
        u0b = 1 - treatment_bal
        u1b = treatment_bal
        
        x0b, x1b = compute_x(A, u0b, u1b, lambda_0)
        
        eps = np.random.normal(0, np.sqrt(sigma_squared), N)
    
    
        Y_opt = (
            mu0
            + tau0 * u0
            + gamma0_0 * x0
            + gamma1_0 * x1
            + eps
        )
        
        Y_bal = (
            mu0
            + tau0 * u0b
            + gamma0_0 * x0b
            + gamma1_0 * x1b
            + eps
        )
    
        # D) Helper function to compute residual sum of squares (RSS) 
        def rss(params, u0, u1, Y):
            '''
            This is a helper function to compute the residual sum of squares, which is
            to be minimised instead of ocmputing the log likelihood specifically.

            Parameters
            ----------
            params : array of shape (, 5)
                An array of parameters which will be unpacked to (\mu, \tau_0, \gamma_0, 
                \gamma_1, \lambda)
            u0 : array of shape (, n)
                Identifier array of units assigned Treatment 0.
            u1 : array of shape (, n)
                Identifier array of units assigned Treatment 1.
            Y : array of shape (, n)
                Sampled response data

            Returns
            -------
            float
                Residual sum of squares (RSS) for the given sampled data and parameter values.
                RSS = \sum_i (Y_i - Y0_i)^2

            '''
            mu, tau, g0, g1, lam = params
            if lam <= 0.1 or lam >= 3.0:
                return 1e12
            x0, x1 = compute_x(A, u0, u1, lam)
            pred = mu + tau * u0 + g0 * x0 + g1 * x1
            return np.sum((Y - pred) ** 2)
        
        # Provide starting values and bounds only for \lambda to avoid blow ups!
        start = np.array([np.mean(Y_opt), 0.7, -0.8, 0.6, 0.5])
        bounds = [(None, None)] * 4 + [(0.1, 3.0)]
    
        # E) Finds MLE estimate by minimising the function 'RSS' defined above. In gaussian models, 
        #    minimising the RSS ans solving for the parameters gives us the MLE estimates.
        opt = minimize(rss, start, args=(u0, u1, Y_opt), method="L-BFGS-B", bounds=bounds)
        theta_hat = opt.x
    
        # Do the same for the balanced design
        opt_b = minimize(rss, theta_hat, args=(u0b, u1b, Y_bal), method="L-BFGS-B", bounds=bounds)
        theta_hat_b = opt_b.x
    
        
        # Create a helper function to establish a grid on which to plot the contour.
        def local_grid(c, scale=1, n=35):
 
            w = max(abs(c) * scale, 0.5)
            return np.linspace(c - w, c + w, n)
        
        # Profile likelihood function
        def profile_LR(i, j, theta_c, treatment, Y):
            """
            The function performs nested optimisation for each grid point using L-BFGS-B
            with bounds inherited from the main parameter bounds, excluding the two
            profiled parameters. This can be computationally expensive for fine grids.
            Computes the profile likelihood ratio surface for a pair of parameters.
        
            This function fixes two parameters (indexed by i and j) over a 2-D grid and,
            for each grid point, re-optimises the remaining parameters to obtain the
            profile residual sum of squares (RSS). It then constructs the likelihood
            ratio statistic surface used to form confidence region contours.
        
            Parameters
            ----------
            i : int
                Index of the first parameter to profile (0-based index in theta vector).
            j : int
                Index of the second parameter to profile (0-based index in theta vector).
            theta_c : ndarray of shape (5,)
                Current parameter estimate (typically the MLE), ordered as
                (mu, tau_0, gamma_0, gamma_1, lambda).
            treatment : ndarray of shape (N,)
                Binary treatment assignment vector (1 = treated, 0 = control).
            Y : ndarray of shape (N,)
                Observed response vector.
        
            Returns
            -------
            gi : ndarray
                1-D grid values for parameter i.
            gj : ndarray
                1-D grid values for parameter j.
            LR : ndarray of shape (len(gi), len(gj))
                Likelihood ratio statistic surface defined as
        
                    LR = N * log(RSS_profile / RSS_hat),
        
                where RSS_hat is the RSS at the MLE and RSS_profile is the minimized
                RSS with parameters i and j fixed at each grid point. Contours of this
                surface can be compared to chi-square critical values to obtain
                approximate confidence regions.
            """
            u0 = 1 - treatment
            u1 = treatment
        
            # adaptive grid method
            def grid(c):
                '''
                A method to dynamically control the xlim and ylim of the plots (and the granularity
                of the contour). This is used to establish the 2-D grid that the contours are computed on. 
                
                Parameters
                ----------
                c : float
                    parameter magnitude, dictating the width of the np.linspace output

                Returns
                -------
                array object of shape (, 50)
                    np.linspace object establishing 1-D of the 2-D grid.

                '''
                w = max(0.5* abs(c), 0.3)
                return np.linspace(c - w, c + w, 50)
            
            # create grid for the contour to be plotted onto.
            gi = grid(theta_c[i])
            gj = grid(theta_c[j])
            
            # establish the likelihood ratio function 
            LR = np.zeros((len(gi), len(gj)))
        
            RSS_hat = rss(theta_c, u0, u1, Y)
        
            # bounds for inner optimization
            inner_bounds = [
                b for k, b in enumerate(bounds) if k not in (i, j)
            ]
        
            for ix, vi in enumerate(gi):
                for jx, vj in enumerate(gj):
        
                    def inner(rest):
                        params = theta_c.copy()
                        params[i] = vi
                        params[j] = vj
        
                        idx = 0
                        for k in range(len(params)):
                            if k not in (i, j):
                                params[k] = rest[idx]
                                idx += 1
        
                        return rss(params, u0, u1, Y)
        
                    start_rest = np.delete(theta_c, [i, j])
        
                    res = minimize(
                        inner,
                        start_rest,
                        method="L-BFGS-B",
                        bounds=inner_bounds
                    )
        
                    LR[ix, jx] = N * np.log(res.fun / RSS_hat)
        
            return gi, gj, LR


    
        # Plotting
        param_names = [r"$\mu$", r"$\tau_0$", r"$\gamma_0$", r"$\gamma_1$", r"$\lambda$"]
        p = len(param_names)
        chi2_val = chi2.ppf(0.95, 2)
    
        fig, axes = plt.subplots(p, p, figsize=(3 * p, 3 * p))
    
        for i in range(p):
            for j in range(p):
    
                ax = axes[i, j]
                if j >= i:
                    ax.axis("off")
                    continue
    
                gi, gj, LR = profile_LR(
                    i, j, theta_hat, treatment_opt, Y_opt
                )

                
                if which_phi==1:
                    colour = "blue"
                elif which_phi == 2:
                    colour = "green"
                else:
                    colour = "purple"
                    
                ax.contour(gj, gi, LR, levels=[chi2_val], colors=colour, linewidths=2)
                    
                gi_b, gj_b, LR_b = profile_LR(
                    i, j, theta_hat_b, treatment_bal, Y_bal
                )

                ax.contour(
                    gj_b, gi_b, LR_b,
                    levels=[chi2_val],
                    colors="black",
                    linestyles="dashed",
                    linewidths=2
                )
    
                ax.plot(theta_hat[j], theta_hat[i], "ro", ms=4)
                ax.plot(theta_hat_b[j], theta_hat_b[i], "ko", ms=4)
                
                ax.axvline(beta_true[j], color='purple', linestyle='--', linewidth=1)
                ax.axhline(beta_true[i], color='purple', linestyle='--', linewidth=1)
    
                ax.set_xlabel(param_names[j])
                ax.set_ylabel(param_names[i])
                ax.grid(True)
    
        plt.tight_layout()
        plt.show()

    
    def bayes_info_matrix(self, treatment, lam_batch, g0_batch, g1_batch, adjacency):
        '''
        Calculates a batch of information matrices comprised of information matrices for 
        each draw from priors p(\gamma_0), p(\gamma_1), and p(\lambda).

        Parameters
        ----------
        treatment : array-like of shape (n,)
            Binary treatment assignment for each unit (0 or 1).
        lam_batch : array-like of shape (B,)
            An array contaiing B draws from the given prior p(\lambda)
        g0_batch : array-like of shape (B,)
            An array contaiing B draws from the given prior p(\gamma_0).
        g1_batch : array-like of shape (B,)
            An array contaiing B draws from the given prior p(\gamma_1).
        adjacency : sparse matrix
            Network adjacency matrix. Different adjacency matrices are permitted to allow for testing
            of misspecified versions of the imported network.

        Returns
        -------
        PyTorch Tensor of shape B x (5 x 5)
            Tensor containing B information matrices for B draws of the priors.

        '''
        assert (
            isinstance(treatment, np.ndarray)
            and treatment.shape == (96,)
            and np.isin(treatment, [0, 1]).all()
        ), "Treatment must be a binary vector of shape (96,)"
        
        assert (
            adjacency is None
            or adjacency.shape == (96, 96)
        ), "adjacency_matrix must be a 96×96 matrix (or sparse array of that size) or None"
        assert lam_batch.ndim == 1, "lam_batch must be 1D"
        assert g0_batch.ndim == 1, "g0_batch must be 1D"
        assert g1_batch.ndim == 1, "g1_batch must be 1D"
    
        B = len(lam_batch)
        assert len(g0_batch) == B, "g0_batch must have same length as lam_batch"
        assert len(g1_batch) == B, "g1_batch must have same length as lam_batch"
        
        # Convert any numpy arrays to torch
        if isinstance(treatment, np.ndarray):
            treatment = torch.tensor(treatment, dtype=torch.float32)
    
        if isinstance(adjacency, np.ndarray):
            adjacency = torch.tensor(adjacency, dtype=torch.float32)
    
        if not isinstance(lam_batch, torch.Tensor):
            lam_batch = torch.tensor(lam_batch, dtype=torch.float32)
    
        if not isinstance(g0_batch, torch.Tensor):
            g0_batch = torch.tensor(g0_batch, dtype=torch.float32)
    
        if not isinstance(g1_batch, torch.Tensor):
            g1_batch = torch.tensor(g1_batch, dtype=torch.float32)
    
        # Ensure all tensors are on same device
        device = adjacency.device
        lam_batch = lam_batch.to(device)
        g0_batch = g0_batch.to(device)
        g1_batch = g1_batch.to(device)
        treatment = treatment.to(device)
    
        # ---- Precompute static parts ----
        u1 = treatment.float()
        u0 = 1 - u1
    
        Au0 = torch.sparse.mm(adjacency, u0.unsqueeze(1)).squeeze(1)
        Au1 = torch.sparse.mm(adjacency, u1.unsqueeze(1)).squeeze(1)
    
        B = lam_batch.shape[0]
        n = self.n_nodes
        n0 = u0.sum()
    
        ones = torch.ones(B, device=device)
    
        Au0_safe = torch.where(Au0 == 0, torch.tensor(1e-10, device=device), Au0)
        Au1_safe = torch.where(Au1 == 0, torch.tensor(1e-10, device=device), Au1)
    
        log_Au0 = torch.log(Au0_safe)
        log_Au1 = torch.log(Au1_safe)
    
        # Raise Au0 (and Au1) to the power of \lambda (for each draw of p(\lambda))
        Au0_lam = Au0.unsqueeze(0) ** lam_batch.unsqueeze(1)
        Au1_lam = Au1.unsqueeze(0) ** lam_batch.unsqueeze(1)
    
        # Compute L for the information matrix
        L = (
            g0_batch.unsqueeze(1) * Au0_lam * log_Au0.unsqueeze(0)
            + g1_batch.unsqueeze(1) * Au1_lam * log_Au1.unsqueeze(0)
        )
    
        # Compute all elements of the information matrix for each draw
        a = Au0_lam.sum(1)
        b = Au1_lam.sum(1)
        c = (u0 * Au0_lam).sum(1)
        d = (u0 * Au1_lam).sum(1)
        e = (Au0_lam**2).sum(1)
        f = (Au0_lam * Au1_lam).sum(1)
        g = (Au1_lam**2).sum(1)
        h = L.sum(1)
        i = (u0 * L).sum(1)
        j = (Au0_lam * L).sum(1)
        k = (Au1_lam * L).sum(1)
        L_sq = (L**2).sum(1)
    
        # Assemble batch of 5×5 matrices across all B draws of the priors
        M = torch.stack([
            torch.stack([n*ones, n0*ones, a, b, h], dim=-1),
            torch.stack([n0*ones, n0*ones, c, d, i], dim=-1),
            torch.stack([a, c, e, f, j], dim=-1),
            torch.stack([b, d, f, g, k], dim=-1),
            torch.stack([h, i, j, k, L_sq], dim=-1)
        ], dim=1)
    
        return M  # (B, 5, 5)
    
    
    
    def pseudo_bayes_phi_or_d(self, treatment, n_draws, which_phi, adjacency_matrix=None, lam=None, g0=None, g1=None):
        '''
        Calculates \phi_1, \phi_2, or D-optimality from the calculated information matrices for 
        each draw from priors p(\gamma_0), p(\gamma_1), and p(\lambda).

        Parameters
        ----------
        treatment : array-like of shape (n,)
            Binary treatment assignment for each unit (0 or 1).
            
        n_draws: integer
            Number of draws from each prior.
            
        which_phi : {1, 2, 'd'}, optional (default=1)
            This is a variable, either 1 or 2 or 'd', to inform the method whether to compute
            phi_1 or phi_2 optimality criterion based on the information matrix.
            
        lam : array-like of shape (B,)
            An array contaiing B draws from the given prior p(\lambda).
            
        g0 : array-like of shape (B,)
            An array contaiing B draws from the given prior p(\gamma_0).
            
        g1 : array-like of shape (B,)
            An array contaiing B draws from the given prior p(\gamma_1).
            
        adjacency_matrix : sparse matrix
            Network adjacency matrix. Different adjacency matrices are permitted to allow for testing
            of misspecified versions of the imported network.

        Returns
        -------
        PyTorch Tensor of shape B x (5 x 5)
            Tensor containing B information matrices for B draws of the priors.

        '''
        assert (
            isinstance(treatment, np.ndarray)
            and treatment.shape == (96,)
            and np.isin(treatment, [0, 1]).all()
        ), "Treatment must be a binary vector of shape (96,)"
        
        assert isinstance(n_draws, int) and n_draws >= 0, "n_draws must be a non‑negative integer"

        assert (
            adjacency_matrix is None
            or adjacency_matrix.shape == (96, 96)
        ), "adjacency_matrix must be a 96×96 matrix (or sparse array of that size) or None"
        assert lam.ndim == 1, "lam_batch must be 1D"
        assert g0.ndim == 1, "g0_batch must be 1D"
        assert g1.ndim == 1, "g1_batch must be 1D"

        assert len(g0) == n_draws, "g0_batch must have same length as lam_batch"
        assert len(g1) == n_draws, "g1_batch must have same length as lam_batch"       
    
        if adjacency_matrix is None:
            adjacency_matrix = self.adjacency_matrix
    
        device = adjacency_matrix.device
        
        if lam is None:
            lam = (torch.randn(n_draws, device=device) * 0.1) + 0.5
        if g0 is None:
            g0  = (torch.randn(n_draws, device=device) * 0.25) + 2.0
        if g1 is None:
            g1  = (torch.randn(n_draws, device=device) * 0.25) + 2.0
    
        M_batch = self.bayes_info_matrix(
            treatment,
            lam_batch=lam,
            g0_batch=g0,
            g1_batch=g1,
            adjacency=adjacency_matrix
        )
    
        if which_phi == 'd':
            sign, logdet = torch.linalg.slogdet(M_batch)
            return -(logdet[sign > 0].mean().item())
    
        M_inv = torch.linalg.inv(M_batch)
    
        if which_phi == 1:
            return M_inv[:, 1, 1].mean().item()
    
        if which_phi == 2:
            return (
                M_inv[:, 2, 2] + M_inv[:, 3, 3] -
                M_inv[:, 2, 3] - M_inv[:, 3, 2]
            ).mean().item()
    
    
    def BAYES_genetic_optimisation_algorithm(
        self,
        which_phi=1,
        adjacency_matrix=None,
        lam=None, g0=None, g1=None,
        no_of_prior_draws=100,
        pop_size=100,
        generations=80,
        elitism=2,
        mutation_rate=0.02,
        restart_rounds=5,
        ls_top_k=4,
        n_jobs=-1
    ):
        '''
        A Bayesian alternative to the previous genetic algorithm, calculating either \phi_1 or \phi_2-optimal design 
        based on the value of which_phi. 
        Step-by-step algorithm below:
        	1) Generate initial population:
                Randomly generate $n$ candidate designs. This will form the initial generation.
            2) Design evaluation:
                Evaluate each design in the generation using the chosen optimality criterion 
                ($\phi_1$-, $\phi_2$- optimality) and rank designs based on optimality.
            3) Local improvement:
                Choose the top $k$ designs and apply coordinate exchange to each design in order to 
                locally improve optimality.
            4) Crossover and mutation:
                By taking the top half of the population as parents, generate new designs using uniform 
                crossover, whereby each child design randomly inherits a treatment from either parent for 
                each unit. Mutation occurs every $N$-th generation to avoid stagnation.
            5) Continue to form next generation:
                Repeat crossover and mutation until the population size reaches $n$. The resulting designs 
                form the next generation.
            6) Termination:
                Repeat the process (from Step 2) until a chosen number of repetitions has been reached. 
                Return the optimal design across all repetitions.

        Parameters
        ----------
        which_phi : {1, 2}, optional (default=1)
            This is an integer-like variable, either 1 or 2, to inform the method whether to compute
            phi_1 or phi_2 optimality criterion based on the information matrix.
            
        adjacency_matrix : sparse matrix or None, optional
            Network adjacency matrix. If None, the method assumes the adjacency 
            matrix of the imported X/Twitter network. Expected to be a sparse matrix for computational
            speed. Different adjacency matrices are permitted so as to 'test' different network structures
            without altering the attributes of the class.
        
        lam : array-like of shape (B,)
            An array contaiing B draws from the given prior p(\lambda).
            
        g0 : array-like of shape (B,)
            An array contaiing B draws from the given prior p(\gamma_0).
            
        g1 : array-like of shape (B,)
            An array contaiing B draws from the given prior p(\gamma_1).
            
        no_of_prior_draws: integer
            Number of draws from each prior.
            
        pop_size: integer, optional (default = 100)
            Determines the population size for each generation within the genetic algorithm.
        
        generations: integer, optional (default = 80)
            Determines the number of generations computed until the algorithm terminates.
            
        elitism: integer, optional (default = 2)
            The number of individuals to carry forward into the next generation and become
            parent designs for the new generation - untouched by local search.
        
        mutation_rate: float, optional (default = 0.02)
            The rate at which mutation can occur within a generation. Kept minimal but non-zero
            to ensure that the algorithm does not settle at a local minimum. 
            
        restart_rounds: integer, optional (default = 5)
            The number of times the main design-searching algorithm restarts. Each restart contains 
            the number of generations given by the variable 'generations'. Optimal designs are saved 
            over generations, so increasing the number of generations may lead to a better result.
            
        ls_top_k: float, optional (default = 4)
            The top percentage of the current population to be optimised via local search, and put
            into the new generation.
            
        n_jobs: integer, optional (default = -1)
            A parameter utilised in Joblib Parallel to inform the method how many iterations (jobs) of the
            specified function should be ran in parallel. The default is -1, which tells Joblib to
            run all possible iterations in parallel simultaneously.

        Returns
        -------
        Assigns a phi_1- (or phi_2)-optimal design to self.treatment
        Returns the phi score for this phi_1- (or phi_2)-optimal design
        '''

        assert isinstance(pop_size, int), "pop_size must be an integer"
        assert pop_size > 0, "pop_size must be a positive integer"
        
        assert isinstance(generations, int), "generations must be an integer"
        assert generations > 0, "generations must be a positive integer"
        
        assert isinstance(elitism, int), "elitism must be an integer"
        assert 0 <= elitism < pop_size, (
            "elitism must be a non‑negative integer strictly less than pop_size"
        )
        
        assert isinstance(mutation_rate, (float, int)), "mutation_rate must be a float"
        assert 0 <= mutation_rate <= 1, "mutation_rate must be between 0 and 1"
        
        assert isinstance(restart_rounds, int), "restart_rounds must be an integer"
        assert restart_rounds > 0, "restart_rounds must be a positive integer"
        
        assert isinstance(ls_top_k, (float, int)), "ls_top_k must be a float"
        assert 0 < ls_top_k <= 100, (
            "ls_top_k must be a percentage in the interval (0, 100]"
        )      
        assert isinstance(n_jobs, int), "n_jobs must be an integer"
        
        if adjacency_matrix is None:
            adjacency_matrix = self.adjacency_matrix
    
        n = self.n_nodes
    
        # SA local search
        def SA_local_search(treatment):
            '''
            The local search algorithm to find a better design with respect to \phi_1- or 
            \phi_2-optimality, utilising simulated annealing so that the search does not fall
            into a local minimum.
            
            Parameters
            ----------
            treatment : array-like of shape (n,)
                Binary treatment assignment for each unit (0 or 1).

            Returns
            -------
            treatment : array-like of shape (n,)
                A 'better' design with respect to \phi_1- or \phi_2-optimality.

            phi_value : float
                    Returns the phi_value (related to the experimental design optimality criterion)
                    - phi_1 is I[2, 2] and
                    - phi_2 is I[3, 3] + I[4, 4] - I[3, 4] - I[4, 3],
                    where I is the information matrix.
            '''
            treatment = treatment.copy()
            phi = self.pseudo_bayes_phi_or_d(treatment, no_of_prior_draws, which_phi, adjacency_matrix=adjacency_matrix, lam=lam, g0=g0, g1=g1)
    
            T = 0.1 * phi
            T_min = 1e-6
            alpha = 0.97
            max_iters = 200
    
            for step in range(max_iters):
                j = np.random.randint(0, n)
                treatment_new = treatment.copy()
                treatment_new[j] ^= 1
    
                phi_new = self.pseudo_bayes_phi_or_d(treatment_new, no_of_prior_draws, which_phi, adjacency_matrix=adjacency_matrix, lam=lam, g0=g0, g1=g1)
    
                dphi = phi_new - phi
    
                if dphi < 0 or np.random.rand() < np.exp(-dphi / T):
                    treatment = treatment_new
                    phi = phi_new
    
                T *= alpha
                if T < T_min:
                    break
    
            return treatment, phi
    
        # This is a helper function to calculate the optimality of a population of designs in parallel
        def evaluate_population(pop):
            '''
            Method to evaluate the optimality of multiple designs in parallel. 

            Parameters
            ----------
            pop : array-like of shape (pop_size, n)
                An array to store all the designs from the population.
                
            Returns
            -------
            Array-like of shape (, pop_size) containing optimality values for all designs in the
            population

            '''
            return Parallel(n_jobs=n_jobs)(
                delayed(self.pseudo_bayes_phi_or_d)(
                    treatment, no_of_prior_draws, which_phi, adjacency_matrix=adjacency_matrix,lam=lam, g0=g0, g1=g1
                )
                for treatment in pop
            )
    
        # Store values for the "best" phi and its corresponding design (treatment)
        global_best_phi = float("inf")
        global_best_design = None
        
        # Begin by for looping over number of restarts (specified by user or 5 by default).
        for restart in range(restart_rounds):
            
            # Initial random population
            population = [np.random.randint(0, 2, n) for _ in range(pop_size)]
            
            # Main genetic algorithm loop below...
            for gen in range(generations):
                
                # A) Calculate optimality of the entire population simultaneously
                #    using the 'evaluate_population' helper method defined above.
                fitness = evaluate_population(population)
                
                # B) Sort by fitness, identifying the smallest phi value out of the
                #    evaluated population.
                order = np.argsort(fitness)
                population = [population[i] for i in order]
                fitness = [fitness[i] for i in order]
    
                best_phi = fitness[0]
                
                # C) Keep the global "best" phi (and its corresponding design) stored for
                #    future use over subsequent restarts
                if best_phi < global_best_phi:
                    global_best_phi = best_phi
                    global_best_design = population[0].copy()
                
                # D) Store subset of best (elite) designs. Caridnality of the set
                #    depends on the user-inputted 'elitism' variable.
                new_pop = population[:elitism]
                
                
                # E) Take top k designs and perform a local coordinate exchange search on them
                #    to improve their optimality. User-inputted variable 'ls_top_k' indicates the
                #    proportion of the current population that is inputted into the previously
                #    defined 'SA_local_search method'.
                ls_candidates = population[:ls_top_k]
                ls_results = Parallel(n_jobs=n_jobs)(
                    delayed(SA_local_search)(ind) for ind in ls_candidates
                )
    
                for ind_new, phi_new in ls_results:
                    new_pop.append(ind_new)   # Add these improved top k% designs to 
                                              # the new generation
                
                # F) The remainder of the population is filled by genetic crossover with the parent
                #    designs. Parent designs are the top elite designs and the new top k% improved
                #    designs. Mutation occurs at the given 'mutation rate' which mutates the child
                #    designs to add diversity to the new population.
                while len(new_pop) < pop_size:
                    
                    # Select two parents from the top-optimal half of the population
                    i1, i2 = np.random.randint(0, pop_size//2, size=2)
                    p1, p2 = population[i1], population[i2]
                    
                    # Uniform crossover - mask dictates which 'gene' is obtained from thich parent.
                    mask = np.random.rand(n) < 0.5
                    child = np.where(mask, p1, p2).copy()
                    
                    # Mutation occurs in child to attain diversity, with a boost occuring every tenth
                    # generation
                    mut = mutation_rate
                    if gen % 10 == 0:
                        mut = 0.05
                    flips = np.random.rand(n) < mut
                    child[flips] ^= 1
                    new_pop.append(child)
                    
                # New population is assigned to the 'population' variable, ready for 
                # the new iteration of the generation for loop.
                population = new_pop
                
        # Once all generations of all specified restarts have elapsed, the global best
        # phi (and its corresponding design) are returned to the user.
        self.treatment = global_best_design.copy()
        return global_best_phi
    
        
    def misspec_bayes_info_matrix(self,
                                       treatment,
                                       adjacency=None,
                                       lam=None,
                                       g0=None,
                                       g1=None,
                                       n_draws=1000):
            '''
            This computes the information matrix as a PyTorch tensor and returns the diagonal entries of its inverse,
            giving the average parameter variances across all prior samples.
            
            Parameters
            ----------
            treatment : array-like of shape (n,)
                Binary treatment assignment for each unit (0 or 1).
                
            which_phi : {1, 2}, optional (default=1)
                This is an integer-like variable, either 1 or 2, to inform the method whether to compute
                phi_1 or phi_2 optimality criterion based on the information matrix.
                
            adjacency_matrix : sparse matrix or None, optional
                Network adjacency matrix. If None, the method assumes the adjacency 
                matrix of the imported X/Twitter network. Expected to be a sparse matrix for computational
                speed. Different adjacency matrices are permitted so as to 'test' different network structures
                without altering the attributes of the class.
            
            lam : array-like of shape (B,)
                An array contaiing B draws from the given prior p(\lambda).
                
            g0 : array-like of shape (B,)
                An array contaiing B draws from the given prior p(\gamma_0).
                
            g1 : array-like of shape (B,)
                An array contaiing B draws from the given prior p(\gamma_1).
                
            n_draws: integer
                Number of draws from each prior.
            
            Returns
            -------
            an array of shape (, 5) of the mean diagonal entries of the information matrices, giving the average variances
            of parameters across all prior draws.
            '''
            
            assert (
                isinstance(treatment, np.ndarray)
                and treatment.shape == (96,)
                and np.isin(treatment, [0, 1]).all()
            ), "Treatment must be a binary vector of shape (96,)"
            
            assert isinstance(n_draws, int) and n_draws >= 0, "n_draws must be a non‑negative integer"
    
            assert (
                adjacency is None
                or adjacency.shape == (96, 96)
            ), "adjacency must be a 96×96 matrix (or sparse array of that size) or None"
            
            assert isinstance(n_draws, int), "n_jobs must be an integer"

            assert lam.ndim == 1, "lam_batch must be 1D"
            assert g0.ndim == 1, "g0_batch must be 1D"
            assert g1.ndim == 1, "g1_batch must be 1D"
    
            assert len(g0) == n_draws, "g0_batch must have same length as lam_batch"
            assert len(g1) == n_draws, "g1_batch must have same length as lam_batch"  
    
            if lam is None:
                lam = torch.randn(n_draws) * 0.1 + 0.5
            if g0 is None:
                g0 = torch.randn(n_draws) * 0.25 + 2.0
            if g1 is None:
                g1 = torch.randn(n_draws) * 0.25 + 2.0
        
                
            if adjacency is None:
                adjacency = self.adjacency_matrix
            
            
        
            # ---- Convert any numpy arrays to torch ----
            if isinstance(treatment, np.ndarray):
                treatment = torch.tensor(treatment, dtype=torch.float32)
        
            if isinstance(adjacency, np.ndarray):
                adjacency = torch.tensor(adjacency, dtype=torch.float32)
        
            if not isinstance(lam, torch.Tensor):
                lam = torch.tensor(lam, dtype=torch.float32)
        
            if not isinstance(g0, torch.Tensor):
                g0 = torch.tensor(g0, dtype=torch.float32)
        
            if not isinstance(g1, torch.Tensor):
                g1 = torch.tensor(g1, dtype=torch.float32)
        
            # Ensure all tensors are on same device
            device = adjacency.device
            lam = lam.to(device)
            g0 = g0.to(device)
            g1 = g1.to(device)
            treatment = treatment.to(device)
        
            # ---- Precompute static parts ----
            u1 = treatment.float()
            u0 = 1 - u1
        
            Au0 = torch.sparse.mm(adjacency, u0.unsqueeze(1)).squeeze(1)
            Au1 = torch.sparse.mm(adjacency, u1.unsqueeze(1)).squeeze(1)
        
            B = n_draws # number of batches
            n = self.n_nodes
            n0 = u0.sum()
        
            ones = torch.ones(B, device=device)
        
            Au0_safe = torch.where(Au0 == 0, torch.tensor(1e-10, device=device), Au0)
            Au1_safe = torch.where(Au1 == 0, torch.tensor(1e-10, device=device), Au1)
        
            log_Au0 = torch.log(Au0_safe)
            log_Au1 = torch.log(Au1_safe)
        
            # ---- Batch power ----
            Au0_lam = Au0.unsqueeze(0) ** lam.unsqueeze(1)
            Au1_lam = Au1.unsqueeze(0) ** lam.unsqueeze(1)
        
            # ---- L(λ,γ) ----
            L = (
                g0.unsqueeze(1) * Au0_lam * log_Au0.unsqueeze(0)
                + g1.unsqueeze(1) * Au1_lam * log_Au1.unsqueeze(0)
            )
        
            # ---- All scalars for each sample ----
            a = Au0_lam.sum(1)
            b = Au1_lam.sum(1)
            c = (u0 * Au0_lam).sum(1)
            d = (u0 * Au1_lam).sum(1)
            e = (Au0_lam**2).sum(1)
            f = (Au0_lam * Au1_lam).sum(1)
            g = (Au1_lam**2).sum(1)
            h = L.sum(1)
            i = (u0 * L).sum(1)
            j = (Au0_lam * L).sum(1)
            k = (Au1_lam * L).sum(1)
            L_sq = (L**2).sum(1)
        
            # ---- Assemble batch of 5×5 matrices ----
            M = torch.stack([
                torch.stack([n*ones, n0*ones, a, b, h], dim=-1),
                torch.stack([n0*ones, n0*ones, c, d, i], dim=-1),
                torch.stack([a, c, e, f, j], dim=-1),
                torch.stack([b, d, f, g, k], dim=-1),
                torch.stack([h, i, j, k, L_sq], dim=-1)
            ], dim=1)
            
            
            M_inv = torch.linalg.inv(M)
    
            
            return (torch.diagonal(M_inv, dim1=1, dim2=2).mean(0))
    
        
    def _BAYES_single_misspec_network(self, adj_dense, p, which_phi, no_of_prior_draws, seed):
        '''
        This is a method to be later parallelised in 'BAYES_edge_misspecification_analysis_parallel'

        Parameters
        ----------
            
        adj_dense : sparse matrix
            Network adjacency matrix. Different adjacency matrices are permitted to allow for testing
            of misspecified versions of the imported network.
        
        p : float
            The misspecification probability to determine network rewiring. For each edge (and potential 
            edge), the edge (or potential edge) is removed (or added) with probability p.
            
        which_phi : {1, 2}
            This is an integer-like variable, either 1 or 2, to inform the method whether to compute
            phi_1 or phi_2 optimality criterion based on the information matrix.
            
        no_of_prior_draws: integer
            Number of draws from each prior.
            
        seed : int
            Sets the seed for each misspecification. This allows for reproducibility across all 
            network misspecification probabilities, p.

        Returns
        -------
        float
             an array of shape (, 5) of the mean diagonal entries of the information matrices, giving the average variances
             of parameters across all prior draws.
        '''
        assert isinstance(no_of_prior_draws, int) and no_of_prior_draws >= 0, "n_draws must be a non‑negative integer"

        assert (
            adj_dense is None
            or adj_dense.shape == (96, 96)
        ), "adjacency must be a 96×96 matrix (or sparse array of that size) or None"
        
        assert isinstance(seed, int), "seed must be an integer"

        assert isinstance(p, float) and 0 <= p <= 1, "p must be a float between 0 and 1 (rewiring probability)"
        assert which_phi in (1, 2, 'd'), "which_phi must be either 1 or 2 or 'd'"
    
        np.random.seed(seed)
        torch.manual_seed(seed)
    
        n_nodes = adj_dense.shape[0]
    
        # single uniform random mask
        R = torch.rand_like(adj_dense)
    
        mask_edges = adj_dense == 1
        mask_non_edges = adj_dense == 0
    
        drop_mask = (R < p) & mask_edges
        add_mask  = (R < p) & mask_non_edges
    
        misspecified_adj = adj_dense.clone()
        misspecified_adj[drop_mask] = 0
        misspecified_adj[add_mask]  = 1
    
        misspecified_adj.fill_diagonal_(0)
        misspecified_adj = torch.maximum(misspecified_adj, misspecified_adj.T)
    
        rw = XTwitterNetworkExpDesign()
        rw.adjacency_matrix = misspecified_adj.to_sparse()
        rw.n_nodes = n_nodes
    
        if which_phi == 'random':
            rw.treatment = np.random.randint(0,2,n_nodes)
    
        elif which_phi == 'balanced':
            half = n_nodes//2
            rw.treatment = np.array([0]*half + [1]*half)
            np.random.shuffle(rw.treatment)
    
        else:
            rw.BAYES_genetic_optimisation_algorithm(
                which_phi=which_phi,
                adjacency_matrix=rw.adjacency_matrix,
                no_of_prior_draws=no_of_prior_draws
            )
    
        # compute variance using TRUE adjacency
        var_of_params = rw.misspec_bayes_info_matrix(
            treatment=rw.treatment,
            adjacency=adj_dense,
            n_draws=no_of_prior_draws
        )
    
        return var_of_params
    
        
    def BAYES_edge_misspecification_analysis_parallel(self, n_seeds=20):
        '''
        A Bayes variant of the 'edge_misspecification_analysis_parallel' method defined previously, whereby the method
        runs B infromation matrix calculations in parallel
        .
        Tests to see how robust $\phi_1$, $\phi_2$ and $D$-optimal designs on the POW-DEG model
        are to network misspecification, by parallelising the above '_BAYES_single_misspec_network' method.
        
        For each misspecification, p, we generate 'n_seeds' misspecified adjacency matrices by removing edges 
        (or adding a potential edges) with probability p, find optimal designs for each misspecified network
        and then calculate the $\phi_1$-optimality of these "optimal" designs with respect to the true, original imported
        network. Efficiencies are calculated by dividing (a) by (b), where: (a) is the $\phi_1$-optimality of the design 
        optimised (via $\phi_1) using the true network; and (b) is the $\phi_1$ optimality of the design (via $\phi_1, \phi_2,
        or $D$) optimised using the misspecified network applied to the true network.
        
        Boxplots of these efficiencies for increasingly misspecified networks are collated by misspecification probabilities
        
        Parameters
        ----------
        n_seeds: integer, optional (default=20)
            The number of seeds to cycle through, corresponding to the number of misspecified versions of the 
            imported network for each misspecification probability p.
        
        Returns
        -------
        Boxplots of efficiencies for increasingly misspecified networks arranged in ascending 
        misspecification probability order. Efficiencies are defined as the quotient of (a) and (b), where:
         (a) is the $\phi_1$-optimality of the design optimised (via $\phi_1) using the true network
         (b) is the $\phi_1$ optimality of the design (via $\phi_1, \phi_2, or $D$) optimised using the 
             misspecified network applied to the true network.
        Each pre-determined value of lambda has its own boxplot to compare across lambda values.       
        '''
        
        assert isinstance(n_seeds, int), "seed must be an integer"
       
    
        misspec_probs = np.array([0.0, 0.05, 0.2, 0.4])
        adj_dense = self.adjacency_matrix.to_dense()
    
        phi_var_of_params = {1: {}, 2: {}, 'd': {}, 'balanced': {}, 'random': {}}
        for which_phi in phi_var_of_params:
            for p in misspec_probs:
                phi_var_of_params[which_phi][p] = []
    
        for which_phi in ['random', 'balanced',1,  2, 'd']:
    
            for p in misspec_probs:
    
                results = Parallel(n_jobs=-1)(
                    delayed(self._BAYES_single_misspec_network)(
                        adj_dense,
                        float(p),
                        which_phi,
                        no_of_prior_draws=100,
                        seed=seed
                    )
                    for seed in range(n_seeds)
                )
    
                phi_var_of_params[which_phi][p] = np.array(results)
    
        # choose which parameter to plot:
        param_idx = 1  # <-- change to correct index
        
        print(phi_var_of_params)
        
        tau0_phi1_opt = [phi_var_of_params[1][p][:, param_idx] for p in misspec_probs]
        tau0_phi2_opt = [phi_var_of_params[2][p][:, param_idx] for p in misspec_probs]
        tau0_d_opt    = [phi_var_of_params['d'][p][:, param_idx] for p in misspec_probs]
        tau0_bal      = [phi_var_of_params['balanced'][p][:, param_idx] for p in misspec_probs]
        tau0_random   = [phi_var_of_params['random'][p][:, param_idx] for p in misspec_probs]
                
        phi_opt = tau0_phi1_opt[0]
            
         # Normalize against baseline (first entry, p=0)
        for i in range(len(misspec_probs)):
            tau0_phi1_opt[i] = phi_opt / tau0_phi1_opt[i]            
            tau0_phi2_opt[i] = phi_opt / tau0_phi2_opt[i]
            tau0_d_opt[i]    = phi_opt / tau0_d_opt[i]
            tau0_bal[i]      = phi_opt / tau0_bal[i]
            tau0_random[i]   = phi_opt / tau0_random[i]

        # Plotting        
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        
        plt.figure(figsize=(10, 6))
        
        group_spacing = 2
        box_width = 0.2
        
        colors = {
            "phi1": "#b7e1a1",
            "phi2": "pink",
            "dopt": "#ffd19b",
            "bal":  "#9ecae1",
            "rnd":  "#d7b5d8"
        }
        
        for i, p in enumerate(misspec_probs):
            base = i * group_spacing
        
            data = [
                tau0_phi1_opt[i],
                tau0_phi2_opt[i],
                tau0_d_opt[i],
                tau0_bal[i],
                tau0_random[i]
            ]
        
            positions = [
                base - 2*box_width,
                base - 1*box_width,
                base,
                base + 1*box_width,
                base + 2*box_width
            ]
        
            bp = plt.boxplot(
                data,
                positions=positions,
                widths=box_width,
                patch_artist=True,
                medianprops=dict(color="black")
            )
        
            bp['boxes'][0].set_facecolor(colors["phi1"])
            bp['boxes'][1].set_facecolor(colors["phi2"])            
            bp['boxes'][2].set_facecolor(colors["dopt"])
            bp['boxes'][3].set_facecolor(colors["bal"])
            bp['boxes'][4].set_facecolor(colors["rnd"])
        
        plt.xticks([i * group_spacing for i in range(len(misspec_probs))], misspec_probs)
        plt.xlabel("Misspecification probability")
        plt.ylabel(r"$\phi_1$-Efficiency")
        plt.title(r"Robustness of Designs to Network Misspecification")
        
        plt.legend(handles=[
            Patch(facecolor=colors["phi1"], label=r"$\phi_1$-optimal"),            
            Patch(facecolor=colors["phi2"], label=r"$\phi_2$-optimal"),
            Patch(facecolor=colors["dopt"], label="D-optimal"),
            Patch(facecolor=colors["bal"],  label="Balanced"),
            Patch(facecolor=colors["rnd"],  label="Random"),
        ])
                
        plt.tight_layout()
        plt.show()


    def _BAYES_process_single_misspec_prior(self, misspec_prior, which_phi, no_of_prior_draws, seed):
        '''
        This is a method to be used in 'BAYES_PRIOR_misspecification_analysis_parallel' to determine the robustness
        of phi- (and D-) optimal designs to prior misspecification.
        
        Parameters
        ----------
        misspec_prior : torch tensor of shape (, no_of_prior_draws)
            This is the tensor containing 'no_of_prior_draws' of a provided prior distribution. These are generated
            in the method 'BAYES_PRIOR_misspecification_analysis_parallel'. 
        
        p : float
            The misspecification probability to determine network rewiring. For each edge (and potential 
            edge), the edge (or potential edge) is removed (or added) with probability p.
            
        which_phi : {1, 2}
            This is an integer-like variable, either 1 or 2, to inform the method whether to compute
            phi_1 or phi_2 optimality criterion based on the information matrix.
            
        no_of_prior_draws: integer
            Number of draws from each prior.
            
        seed : int
            Sets the seed for each misspecification. This allows for reproducibility across all 
            network misspecification probabilities, p.

        
        Returns
        -------
        an array of shape (, 5) of the mean diagonal entries of the information matrices, giving the average variances
        of parameters across all prior draws.
        
        '''
    
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        n_nodes = len(self.treatment)
    
        lam = torch.randn(no_of_prior_draws) * 0.1 + (0.5 + misspec_prior)
        g0 = torch.randn(no_of_prior_draws) * 0.25 + 2.0
        g1 = torch.randn(no_of_prior_draws) * 0.25 + 2.0
        
        real_lam = torch.randn(no_of_prior_draws) * 0.1 + 0.5
        real_g0 = torch.randn(no_of_prior_draws) * 0.25 + 2.0
        real_g1 = torch.randn(no_of_prior_draws) * 0.25 + 2.0       
        
        rw = XTwitterNetworkExpDesign()
        rw.adjacency_matrix = self.adjacency_matrix
        rw.n_nodes = n_nodes
    
        if which_phi == 'random':
            rw.treatment = np.random.randint(0,2,n_nodes)
    
        elif which_phi == 'balanced':
            half = n_nodes//2
            rw.treatment = np.array([0]*half + [1]*half)
            np.random.shuffle(rw.treatment)
    
        else:
            rw.BAYES_genetic_optimisation_algorithm(
                which_phi=which_phi,
                adjacency_matrix=rw.adjacency_matrix, lam=lam, g0=g0, g1=g1,
                no_of_prior_draws=no_of_prior_draws
            )
    
        # compute variance using TRUE adjacency
        var_of_params = rw.misspec_bayes_info_matrix(
            treatment=rw.treatment,
            adjacency=self.adjacency_matrix,
            lam= real_lam,
            g0 = real_g0,
            g1 = real_g1,
            n_draws=no_of_prior_draws
        )
    
        return var_of_params


    def BAYES_PRIOR_misspecification_analysis_parallel(self, n_seeds=20):
        
        
        assert isinstance(n_seeds, int), "seed must be an integer"

    
        misspec_prior = np.array([0.0, 0.2, 0.4, 0.6])
    
        phi_var_of_params = {1: {}, 2: {}, 'd': {}, 'balanced': {}, 'random': {}}
        for which_phi in phi_var_of_params:
            for p in misspec_prior:
                phi_var_of_params[which_phi][p] = []
    
        for which_phi in ['random', 'balanced',1,  2, 'd']:
    
            for p in misspec_prior:
    
                results = Parallel(n_jobs=-1)(
                    delayed(self._BAYES_process_single_misspec_prior)(
                        which_phi=which_phi,
                        misspec_prior=float(p),
                        no_of_prior_draws=50,
                        seed=seed
                    )
                    for seed in range(n_seeds)
                )
    
                phi_var_of_params[which_phi][p] = np.array(results)
    
        # choose which parameter to plot:
        param_idx = 1  # <-- change to correct index
        
        print(phi_var_of_params)
        
        tau0_phi1_opt = [phi_var_of_params[1][p][:, param_idx] for p in misspec_prior]
        tau0_phi2_opt = [phi_var_of_params[2][p][:, param_idx] for p in misspec_prior]
        tau0_d_opt    = [phi_var_of_params['d'][p][:, param_idx] for p in misspec_prior]
        tau0_bal      = [phi_var_of_params['balanced'][p][:, param_idx] for p in misspec_prior]
        tau0_random   = [phi_var_of_params['random'][p][:, param_idx] for p in misspec_prior]
                
        baseline = tau0_phi1_opt[0].copy()
        
        for i in range(len(misspec_prior)):
            tau0_phi1_opt[i] = baseline / tau0_phi1_opt[i]
            tau0_phi2_opt[i] = baseline / tau0_phi2_opt[i]
            tau0_d_opt[i]    = baseline / tau0_d_opt[i]
            tau0_bal[i]      = baseline / tau0_bal[i]
            tau0_random[i]   = baseline / tau0_random[i]
        

        # PLotting
        plt.figure(figsize=(10, 6))
        
        group_spacing = 2
        box_width = 0.2
        
        colors = {
            "phi1": "#b7e1a1",
            "phi2": "pink",
            "dopt": "#ffd19b",
            "bal":  "#9ecae1",
            "rnd":  "#d7b5d8"
        }
        
        for i, p in enumerate(misspec_prior):
            base = i * group_spacing
        
            data = [
                tau0_phi1_opt[i],
                tau0_phi2_opt[i],
                tau0_d_opt[i],
                tau0_bal[i],
                tau0_random[i]
            ]
        
            positions = [
                base - 2*box_width,
                base - 1*box_width,
                base,
                base + 1*box_width,
                base + 2*box_width
            ]
        
            bp = plt.boxplot(
                data,
                positions=positions,
                widths=box_width,
                patch_artist=True,
                medianprops=dict(color="black")
            )
        
            bp['boxes'][0].set_facecolor(colors["phi1"])
            bp['boxes'][1].set_facecolor(colors["phi2"])
            bp['boxes'][2].set_facecolor(colors["dopt"])
            bp['boxes'][3].set_facecolor(colors["bal"])
            bp['boxes'][4].set_facecolor(colors["rnd"])
        
        plt.xticks([i * group_spacing for i in range(len(misspec_prior))], misspec_prior)
        plt.xlabel("Prior misspecification magnitude")
        plt.ylabel(r"$\phi_1$-efficiency")
        plt.title(r"Robustness of designs to prior misspecification")
        
        plt.legend(handles=[
            Patch(facecolor=colors["phi1"], label=r"$\phi_1$-optimal"),            
            Patch(facecolor=colors["phi2"], label=r"$\phi_2$-optimal"),
            Patch(facecolor=colors["dopt"], label="D-optimal"),
            Patch(facecolor=colors["bal"],  label="Balanced"),
            Patch(facecolor=colors["rnd"],  label="Random"),
        ])
        
        plt.tight_layout()
        plt.show()

    def point_prior_conf_int(self, mu, sigma_squared, which_phi=1):
        """
        Plots pairwise confidence regions for the parameters of the linear network
        effects model (\mu, \tau_0, \gamma_0, \gamma_1) arranged in a scatterplot matrix layout.
        
        Parameters
        ----------
        
        mu : float
            The grand mean paramater of the linear network effects model.
        
        sigma_squared : float
            The known variance to be used when generating data and forming the profile loglikelihood 
            confidence interval.
        
        which_phi : {1, 2}, optional (default=1)
            This is an integer-like variable, either 1 or 2, to inform the method whether to compute
            phi_1 or phi_2 optimality criterion based on the information matrix.
            
        Returns
        -------
        Pairwise parameter estimate 95%-confidence regions for the model parameters defined in the POW-DEG model,
        arranged in a scatterplot matrix layout.
        
        """
        
        assert which_phi in (1, 2), "which_phi must be either 1 or 2"
        assert isinstance(mu, (float)), "mu must be a float."
        assert isinstance(sigma_squared, float) and sigma_squared > 0, "sigma_squared must be a positive float"
    
        # Find the optimal design 
        self.genetic_optimisation_algorithm(
               which_phi=which_phi,
               adjacency_matrix=None,
               is_linear=True
           )
        
        self.adjacency_matrix = self.adjacency_matrix.to_dense().cpu().numpy()

    
        u1_opt = self.treatment
        u1_opt = u1_opt.astype(int)
        u0_opt = 1 - u1_opt
    
        Au0_opt = self.adjacency_matrix @ u0_opt
        Au1_opt = self.adjacency_matrix @ u1_opt
    
        n = len(u1_opt)
    
        # Find the canoniclal {0, 1, 0, 1, ...} balanced design
        
        u1_bal = np.array([0, 1] * (n // 2))
        
        u0_bal = 1 - u1_bal
        u1_bal = u1_bal.astype(int)
    
        Au0_bal = self.adjacency_matrix @ u0_bal
        Au1_bal = self.adjacency_matrix @ u1_bal
    
        
        # Establish true parameter values for simulation and MLE estimation
        tau = np.array([0.8, 0.0])   # tau_1 fixed at zero
        beta_true = np.array([mu, tau[0], self.gamma_0, self.gamma_1])
        eps = np.random.normal(0, sigma_squared, n)
    
        # Create data for both designs
        Y_opt = (
            mu
            + tau[u1_opt]
            + self.gamma_0 * (Au0_opt) ** self.lam
            + self.gamma_1 * (Au1_opt) ** self.lam
            + eps
        )
    
        # Compile design matrices
        X_opt = np.column_stack((np.ones(n), u0_opt, Au0_opt, Au1_opt))
        X_bal = np.column_stack((np.ones(n), u0_bal, Au0_bal, Au1_bal))
    
        # Estimate parameter using OLS
        info_opt = X_opt.T @ X_opt
        info_bal = X_bal.T @ X_bal
        
        
        beta_hat_opt = np.linalg.inv(info_opt) @ X_opt.T @ Y_opt
        beta_hat_bal = np.linalg.inv(info_bal) @ X_bal.T @ Y_opt
    
        # ----------------------------
        # 7. F CRITICAL VALUE
        # ----------------------------
        p = X_opt.shape[1]
        alpha = 0.95
        f_stat = p * f.ppf(alpha, p, n - p)
    
        # ----------------------------
        # 8. PLOTTING
        # ----------------------------
        fig, axes = plt.subplots(p, p, figsize=(12, 12))
    
        symbols = [r'$\mu$', r'$\tau_0$', r'$\gamma_0$', r'$\gamma_1$']
    
        for m in range(p):
            for k in range(m):
    
                ax = axes[m, k]
    
                # Grid centered on both estimates
                x_min = min(beta_hat_opt[m], beta_hat_bal[m]) - 1
                x_max = max(beta_hat_opt[m], beta_hat_bal[m]) + 1
                y_min = min(beta_hat_opt[k], beta_hat_bal[k]) - 1
                y_max = max(beta_hat_opt[k], beta_hat_bal[k]) + 1
    
                x = np.linspace(x_min, x_max, 400)
                y = np.linspace(y_min, y_max, 400)
                Xg, Yg = np.meshgrid(x, y)
    
                def quad_form(beta_hat, info_sub):
                    diffs = np.stack(
                        [Xg - beta_hat[m], Yg - beta_hat[k]], axis=-1
                    )
                    return np.einsum(
                        "...i,ij,...j->...",
                        diffs,
                        info_sub,
                        diffs,
                    )
    
                Z_opt = quad_form(
                    beta_hat_opt,
                    info_opt[np.ix_([m, k], [m, k])]
                )
    
                Z_bal = quad_form(
                    beta_hat_bal,
                    info_bal[np.ix_([m, k], [m, k])]
                )
                
                if which_phi ==1:
                    colour = 'blue'
                elif which_phi ==2:
                    colour = 'green'
    
                # Balanced (grey dashed)
                ax.contour(
                    Xg, Yg, Z_bal,
                    levels=[f_stat],
                    colors='black',
                    linestyles='--',
                    linewidths=1.0,
                )
    
                ax.contour(
                    Xg, Yg, Z_opt,
                    levels=[f_stat],
                    colors=colour,
                    linewidths=1.3,
                    alpha=0.6
                )
    
                ax.scatter(
                    beta_hat_bal[m], beta_hat_bal[k],
                    color='black', s=12
                )
                ax.scatter(
                    beta_hat_opt[m], beta_hat_opt[k],
                    color='red', s=12
                )
                # True-value reference lines
                ax.axvline(beta_true[m], color='purple', linestyle='--', linewidth=1)
                ax.axhline(beta_true[k], color='purple', linestyle='--', linewidth=1)
    
                ax.set_xlabel(symbols[m])
                ax.set_ylabel(symbols[k])
                ax.set_aspect('equal', 'box')
                ax.grid(True, linestyle='--', alpha=0.5)
    
            # Hide upper triangle
            for k in range(m, p):
                axes[m, k].set_visible(False)
    
        plt.tight_layout()
        plt.show()
        
    def linear_POWDEG_balanced_designs_for_different_priors(self, which_phi=1):
        '''
        Produces box plots for the phi_1- (or phi_2-) efficiencies for 100 balanced designs on the imported network
        under different priors for lambda. The default priors involved are:
            a) p(\lambda) ~ p(0.4)=p(0.6)=0.5
            b) p(\lambda) ~ U[0.5, 1]
            c) p(\lambda) ~ N(0.5, 0.5)
            d) p(\lambda) ~ Beta(2.0, 5.0)

        Parameters
        ----------
        which_phi : {1, 2}
            This is an integer-like variable, either 1 or 2, to inform the method whether to compute
            phi_1 or phi_2 optimality criterion based on the information matrix.

        Returns
        -------
        Produces box plots for the phi_1- (or phi_2-) efficiencies for 100 balanced designs on the imported network
        under different priors for lambda.

        '''
        
        assert which_phi in (1, 2), "which_phi must be either 1 or 2"
    
        np.random.seed(400)
    
        # Priors
        lam_disc = np.random.choice([0.4, 0.6], size=100, p=[0.5, 0.5])
        lam_uni  = np.random.uniform(0.5, 1, size=100)
        lam_norm = np.random.normal(0.5, 0.1, 100)
        lam_beta = np.random.beta(2.0, 2.0, size=100)
    
        priors = [lam_disc, lam_uni, lam_norm, lam_beta]
    
        # g parameters
        g0 = -0.3 * np.ones(100)
        g1 =  0.4 * np.ones(100)
    
        # Balanced designs
        n = 96
        init_treatment = np.tile([0, 1], n // 2)
        balanced_batch = np.array([np.random.permutation(init_treatment) for _ in range(100)])
    
        # Store efficiencies
        phi_balanced = [[] for _ in range(4)]
    
        for i, prior in enumerate(priors):
    
            # Optimal Bayesian design value
            phi_opt = self.BAYES_genetic_optimisation_algorithm(
                which_phi=which_phi, lam=prior, g0=g0, g1=g1
            )
    
            # Evaluate balanced designs
            for design in balanced_batch:
                phi = self.pseudo_bayes_phi_or_d(
                    treatment=design,
                    which_phi=which_phi,
                    n_draws=100,
                    lam=prior,
                    g0=g0,
                    g1=g1
                )
    
                phi_balanced[i].append(phi_opt/phi)   # efficiency
    
        # Boxplot
        plt.boxplot(
            phi_balanced,
            vert=True,
            patch_artist=True,
            boxprops=dict(facecolor='lightblue'),
            medianprops=dict(color='red')
        )
    
        plt.xticks(
            [1,2,3,4],
            ['$p(0.4)=p(0.6)=0.5$',
             r'$U(0.5,1)$',
             r'$\mathcal{N}(0.5,0.1)$',
             r'$\mathrm{Beta}(2,2)$']
        )
    
        plt.title(fr'$\phi_{which_phi}$-efficiency Distributions for Various Priors on $\lambda$')
        plt.ylabel(fr'$\phi_{which_phi}$-efficiency')
        plt.xlabel(r'Prior $p(\lambda)$')
        plt.grid(True)
        plt.show()
      




### CODE TO PRODUCE FIGURES BELOW -- UNCOMMENT ONE LAYER

### Figure 1
#model = XTwitterNetworkExpDesign()
#model.plot_network()

### Figure 2
#model = XTwitterNetworkExpDesign()
#model.genetic_optimisation_algorithm(which_phi=1)
#model.plot_network()


### Figure 3
#model = XTwitterNetworkExpDesign()
#model.edge_misspecification_analysis_parallel(n_seeds=20)


### Figure 4
#for which_phi in [1, 2]:
#    model = XTwitterNetworkExpDesign()
#    model.linear_POWDEG_balanced_designs_for_different_priors(which_phi = which_phi)

### Figure 5
# model = XTwitterNetworkExpDesign()
# model.BAYES_edge_misspecification_analysis_parallel(n_seeds=10)

### Figure 6
# model = XTwitterNetworkExpDesign()
# model.BAYES_PRIOR_misspecification_analysis_parallel(n_seeds = 20)

### Figure 7
#for which_phi in [1, 2]:
#   model = XTwitterNetworkExpDesign()
#   model.point_prior_conf_int(mu=0, sigma_squared=0.1, which_phi = which_phi)

### Figure 8
#for which_phi in [1, 2]:
#   model = XTwitterNetworkExpDesign()
#   model.plot_profile_nonlinear_loglike_conf_region(sigma_squared=0.1, which_phi = which_phi)



#### Code to produce Table 1
#index = 0
# assortativities = []
# modularities = []

# from networkx.algorithms.community.quality import modularity

# for lam in [0.5, 0.75]:
#     for gamma_0 in [0.3, 0.6]:
#         for gamma_1 in [0.4, 0.7]:

#             model = XTwitterNetworkExpDesign()
#             # if lam, gamma_0, gamma_1 are parameters, you likely need:
#             # model.set_params(lam=lam, gamma_0=gamma_0, gamma_1=gamma_1)

#             # ---------- PHI 1 DESIGN ----------
#             model.genetic_optimisation_algorithm(which_phi=1)
#             model.plot_network(save_image_as=index)
#             index += 1

#             # SAFELY assign treatments to nodes
#             nodes = list(model.graph.nodes())
#             assert len(nodes) == len(model.treatment), "Treatment vector length mismatch"

#             nx.set_node_attributes(
#                 model.graph,
#                 {nodes[i]: int(model.treatment[i]) for i in range(len(nodes))},
#                 "treatment"
#             )

#             # assortativity
#             r = nx.attribute_assortativity_coefficient(model.graph, "treatment")
#             assortativities.append(r)

#             # modularity (guard against empty partitions)
#             part0 = [n for n in nodes if model.graph.nodes[n]["treatment"] == 0]
#             part1 = [n for n in nodes if model.graph.nodes[n]["treatment"] == 1]

#             if len(part0) > 0 and len(part1) > 0:
#                 Q = modularity(model.graph, [part0, part1])
#             else:
#                 Q = float("nan")
#             modularities.append(Q)

#             # ---------- PHI 2 DESIGN ----------
#             model.genetic_optimisation_algorithm(which_phi=2)
#             model.plot_network(save_image_as=index)
#             index += 1

#             # Reassign treatments again (IMPORTANT)
#             nodes = list(model.graph.nodes())
#             nx.set_node_attributes(
#                 model.graph,
#                 {nodes[i]: int(model.treatment[i]) for i in range(len(nodes))},
#                 "treatment"
#             )

#             r = nx.attribute_assortativity_coefficient(model.graph, "treatment")
#             assortativities.append(r)

#             part0 = [n for n in nodes if model.graph.nodes[n]["treatment"] == 0]
#             part1 = [n for n in nodes if model.graph.nodes[n]["treatment"] == 1]

#             Q = modularity(model.graph, [part0, part1])
#             modularities.append(Q)

#print("Assortativities:", assortativities)
#print("Modularities:", modularities)





