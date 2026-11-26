import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from scipy.linalg import eigh

h_bar = 1.054571817 * pow(10, -34)

x_sym = sp.Symbol('x')
constants = {}
symbols = {'x': x_sym}
print('Will your function use any constants?\n1 for Yes\n2 for no')
choice = int(input())
if choice == 1:
    print('How many constants will be needed?')
    constants_index = int(input())
    
    for i in range(0, constants_index):
        name = input(rf'Enter the name of constant {i+1}: ')
        value = float(input(rf'Enter the value of {name}: '))
        constants[name] = value
        
        for name in constants:
            symbols[name] = sp.Symbol(name)
        

print('Input the potential:')
Potential = input()
potential_expression = sp.sympify(Potential, locals=symbols)
potential_expression = potential_expression.subs({
    symbols[name]: value for name, value in constants.items()})
potential_function = sp.lambdify(x_sym, potential_expression, modules='numpy')

print('Input the mass of the particle:')
Mass = float(input())

print('Input the distance of observation:')
Length = float(input())

print('Input the desired state:')
State = int(input())

print('Input the name of the system:')
Name = input()

def V(x):
    return potential_function(x)

def autosolver(m, L, n):
    def prob_density(wavefunction):
        return np.abs(wavefunction)**2
    
    N = 1000
    if State < 0 or State >= N:
        raise ValueError(f'State must be between 0 and {N-1}')
    
    dx = L / (N + 1)
    x = np.linspace(dx, L-dx, N)
    
    a = ((h_bar**2)/(2*m*(dx**2)))
    
    T_matrix = np.diag(np.full(N,2*a))+np.diag(np.full(N-1,-a),1)+np.diag(np.full(N-1,-a),-1)
    V_matrix = np.diag(np.full(N, 0))
    for i in range(0, N):
        V_matrix[i][i] = V(x[i])
    H = T_matrix + V_matrix
    
    energies, wavefunctions = eigh(H)
    psi = wavefunctions/np.sqrt(dx)
    
    plt.plot(x, psi[:,n])
    plt.xlabel('x / m')
    plt.grid()
    plt.title(rf'$\psi_{{{n}}}$')
    plt.show()
    
    plt.plot(x, prob_density(psi[:,n]))
    plt.grid()
    plt.xlabel('x / m')
    plt.title(rf'$\mid\psi_{{{n}}}\mid^2$')
    plt.show()
    
    return energies[n]

Energy = autosolver(Mass, Length, State)
print(f'The energy of {Name} is {Energy} J')
