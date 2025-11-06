import numpy as np
from scipy.linalg import eigh
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# --- Beam Element Matrices ---
def spring_element_stiffness(K):
    return np.array([
        [K,-K],
        [-K,K]
    ])

# --- Beam Element Matrices ---
def beam_element_stiffness(E, I, L):
    return np.array([
        [12*E*I/L**3, 6*E*I/L**2, -12*E*I/L**3, 6*E*I/L**2],
        [6*E*I/L**2, 4*E*I/L, -6*E*I/L**2, 2*E*I/L],
        [-12*E*I/L**3, -6*E*I/L**2, 12*E*I/L**3, -6*E*I/L**2],
        [6*E*I/L**2, 2*E*I/L, -6*E*I/L**2, 4*E*I/L]
    ])

def beam_element_mass(rho, A, L):
    coeff = rho * A * L / 420
    return coeff * np.array([
        [156, 22*L, 54, -13*L],
        [22*L, 4*L**2, 13*L, -3*L**2],
        [54, 13*L, 156, -22*L],
        [-13*L, -3*L**2, -22*L, 4*L**2]
    ])

# --- Assembling Global Matrices ---
def assemble_global_matrices(n_nodes, elements, E, I, rho, A, L):
    n_dof = 2 * n_nodes
    K_global = np.zeros((n_dof, n_dof))
    M_global = np.zeros((n_dof, n_dof))

    for (n1, n2) in elements:
        k_e = beam_element_stiffness(E, I, L)
        m_e = beam_element_mass(rho, A, L)
        dof_indices = [2*n1, 2*n1+1, 2*n2, 2*n2+1]

        for i in range(4):
            for j in range(4):
                K_global[dof_indices[i], dof_indices[j]] += k_e[i, j]
                M_global[dof_indices[i], dof_indices[j]] += m_e[i, j]

    return K_global, M_global

def add_spring_global_k(K, M, spring_k, spring_n, elements):
    dof_indices = [2*spring_n, 2*spring_n+1, 2*128, 2*128+1]
    k_s = spring_element_stiffness(spring_k)
    for i in range(2):
            for j in range(2):
                K[dof_indices[i], dof_indices[j]] += k_s[i, j]
                M[dof_indices[i], dof_indices[j]] += 0
    return K


# --- Apply Boundary Conditions ---
def apply_boundary_conditions(K, M, fixed_dofs):
    dofs = np.arange(K.shape[0])
    free_dofs = np.setdiff1d(dofs, fixed_dofs)
    return K[np.ix_(free_dofs, free_dofs)], M[np.ix_(free_dofs, free_dofs)]

# --- Solve for Frequencies ---
def solve_natural_frequencies(K, M, num_modes):
    eigenvalues, _ = eigh(K, M)
    frequencies = np.sqrt(np.maximum(eigenvalues, 0)) / (2 * np.pi)
    return frequencies[:num_modes]

# --- Error Analysis ---
def compute_relative_error(ref, test):
    return np.abs((test - ref) / ref) * 100

def frequency_response_analysis_with_motor(K_red, M_red, C_red, node_idx, motor_position, motor_force_amplitude, fixed_dofs, total_nodes):
    freq_range = np.arange(1, 601, 1)
    full_dofs = np.arange(2 * total_nodes)
    free_dofs = np.setdiff1d(full_dofs, fixed_dofs)

    full_motor_dof = 2 * motor_position
    if full_motor_dof not in free_dofs:
        raise ValueError("Motor DOF is constrained!")

    reduced_motor_dof = np.where(free_dofs == full_motor_dof)[0][0]
    reduced_node_idx = node_idx if node_idx >= 0 else K_red.shape[0] + node_idx

    F_red = np.zeros(K_red.shape[0])
    F_red[reduced_motor_dof] = motor_force_amplitude

    response = np.zeros_like(freq_range, dtype=complex)
    response_m = np.zeros_like(freq_range, dtype=complex)
    response_root = np.zeros_like(freq_range, dtype=complex)

    for i, omega in enumerate(2 * np.pi * freq_range):
        Z = -omega**2 * M_red + 1j * omega * C_red + K_red
        W = np.linalg.solve(Z, F_red)
        response[i] = np.abs(W[reduced_node_idx])
        response_m[i] = np.abs(W[motor_position])
        if omega == 2 * np.pi * 32: #Set frequency at which bending stress is calculated
            response_root = np.abs(W)

    max_displacement = np.max(response)
    print(f"Maximum displacement: {max_displacement:.5e} meters")

    plt.figure(figsize=(10, 6))
    plt.plot(freq_range, response, label='Displacement Amplitude')
    plt.xlabel('Excitation Frequency (Hz)')
    plt.ylabel('Amplitude (m)')
    plt.yscale('log')
    motor_x = motor_position * (0.5 / (total_nodes - 1))
    plt.title(f'Steady-State Response at tip with Harmonic Force at {motor_x:.3f} m from Root')
    plt.grid(which="both", linestyle="--")
    plt.legend()
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.plot(freq_range, response_m, label='Displacement Amplitude')
    plt.xlabel('Excitation Frequency (Hz)')
    plt.ylabel('Amplitude (m)')
    plt.yscale('log')
    motor_x = motor_position * (0.5 / (total_nodes - 1))
    plt.title(f'Steady-State Response at Motor Position with Harmonic Force at {motor_x:.3f} m from Root')
    plt.grid(which="both", linestyle="--")
    plt.legend()
    plt.show()

    return response_root

def frequency_response_analysis_with_motor_modified(K_red, M_red, C_red, node_idx, motor_position, motor_force_amplitude, fixed_dofs, total_nodes):
    freq_range = np.arange(1, 601, 1)
    full_dofs = np.arange(2 * total_nodes)
    free_dofs = np.setdiff1d(full_dofs, fixed_dofs)

    full_motor_dof = 2 * motor_position
    if full_motor_dof not in free_dofs:
        raise ValueError("Motor DOF is constrained!")

    reduced_motor_dof = np.where(free_dofs == full_motor_dof)[0][0]
    reduced_node_idx = node_idx if node_idx >= 0 else K_red.shape[0] + node_idx

    F_red = np.zeros(K_red.shape[0])
    F_red[reduced_motor_dof] = motor_force_amplitude

    response = np.zeros_like(freq_range, dtype=complex)
    response_m = np.zeros_like(freq_range, dtype=complex)
    response_root = np.zeros_like(freq_range, dtype=complex)

    for i, omega in enumerate(2 * np.pi * freq_range):
        Z = -omega**2 * M_red + 1j * omega * C_red + K_red
        W = np.linalg.solve(Z, F_red)
        response[i] = np.abs(W[reduced_node_idx])
        response_m[i] = np.abs(W[motor_position])
        if omega == 2 * np.pi * 32: #Set frequency at which bending stress is calculated
            response_root = np.abs(W)

    max_displacement = np.max(response)
    print(f"Maximum displacement: {max_displacement:.5e} meters")

    plt.figure(figsize=(10, 6))
    plt.plot(freq_range, response, label='Displacement Amplitude')
    plt.xlabel('Excitation Frequency (Hz)')
    plt.ylabel('Amplitude (m)')
    plt.yscale('log')
    motor_x = motor_position * (0.5 / (total_nodes - 1))
    plt.title(f'Steady-State Response at tip with Harmonic Force at {motor_x:.3f} m from Root with Spring')
    plt.grid(which="both", linestyle="--")
    plt.legend()
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.plot(freq_range, response_m, label='Displacement Amplitude')
    plt.xlabel('Excitation Frequency (Hz)')
    plt.ylabel('Amplitude (m)')
    plt.yscale('log')
    motor_x = motor_position * (0.5 / (total_nodes - 1))
    plt.title(f'Steady-State Response at Motor Position with Harmonic Force at {motor_x:.3f} m from Root with Spring')
    plt.grid(which="both", linestyle="--")
    plt.legend()
    plt.show()

    return response_root

# --- Error Estimation Function ---
def estimate_required_nodes_for_error(freqs_ref, E, I, rho, A, L_total, fixed_dofs, error_threshold=0.1):
    test_nodes = [4, 8, 16, 32, 64]
    all_errors = []

    for n in test_nodes:
        L = L_total / (n - 1)
        elems = [(i, i+1) for i in range(n - 1)]
        K_og, M_og = assemble_global_matrices(n, elems, E, I, rho, A, L)
        K, M = apply_boundary_conditions(K_og, M_og, fixed_dofs)
        freqs = solve_natural_frequencies(K, M, 4)
        err = compute_relative_error(freqs_ref, freqs)
        all_errors.append(err)
        print(f"\n{n} nodes: {freqs}\nRelative Error: {err}")

    max_errs = [max(e) for e in all_errors]
    node_counts = np.array(test_nodes)
    interp = interp1d(node_counts, max_errs, kind='linear', fill_value='extrapolate')

    x_fine = np.linspace(4, 100, 300)
    plt.figure(figsize=(10, 6))
    plt.plot(node_counts, max_errs, 'ko', label='Max Error', markersize=8)
    plt.plot(x_fine, interp(x_fine), 'b-', label='Linear Interp')
    plt.axhline(y=error_threshold, color='r', linestyle=':', label=f'{error_threshold}% Error')

    idx_target = np.argmin(np.abs(interp(x_fine) - error_threshold))
    nodes_needed = int(np.ceil(x_fine[idx_target]))

    plt.plot(nodes_needed, error_threshold, 'ro')
    plt.text(nodes_needed+2, error_threshold*1.5, f"{nodes_needed} nodes\nfor <{error_threshold}% error")
    plt.yscale('log')
    plt.grid(True, which="both", ls="--")
    plt.title("Max Relative Error vs Nodes")
    plt.xlabel("Number of Nodes")
    plt.ylabel("Max Relative Error (%)")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"\nEstimated nodes needed for <{error_threshold}% error: {nodes_needed}")
    return nodes_needed


def compute_dynamic_bending_stress(E, I, L_total, response, node_idx):
    dx = L_total / 127
    y_max = 0.005  # Outer fiber distance for rectangular section approx.
    stress = E * (response[1]/dx) * y_max
    print(f"\n Stress at root: {stress} Pa")
    return stress

# --- Main Analysis ---
def run_analysis():
    E = 68e9
    I = 5e-9
    rho = 2700
    A = 6e-4
    L_total = 0.5
    fixed_dofs = [0, 1]

    n_ref = 128
    L_ref = L_total / (n_ref - 1)
    elems_ref = [(i, i+1) for i in range(n_ref - 1)]
    K_og, M_og = assemble_global_matrices(n_ref, elems_ref, E, I, rho, A, L_ref)
    K_ref, M_ref = apply_boundary_conditions(K_og, M_og, fixed_dofs)
    freqs_ref = solve_natural_frequencies(K_ref, M_ref, 4)

    print(f"\nFrequencies for 128-element mesh: {freqs_ref}")

    C_ref = 0.008 * np.eye(K_ref.shape[0])
    motor_position = int((0.15/0.5) * (n_ref - 1))
    motor_force_amplitude = 1e3

    response = frequency_response_analysis_with_motor(
        K_red=K_ref,
        M_red=M_ref,
        C_red=C_ref,
        node_idx=-2,
        motor_position=motor_position,
        motor_force_amplitude=motor_force_amplitude,
        fixed_dofs=fixed_dofs,
        total_nodes=n_ref
    )

    estimate_required_nodes_for_error(freqs_ref, E, I, rho, A, L_total, fixed_dofs)

    stress = compute_dynamic_bending_stress(E, I, L_total, response, node_idx=0)
    print(f"Dynamic bending stress at root: {stress:.5e} Pa")

    # print(f"Addition of 1 kg mass at Motor")
    # M_og[76,76] += 100
    # K_ref, M_ref = apply_boundary_conditions(K_og, M_og, fixed_dofs)
    # freqs_ref = solve_natural_frequencies(K_ref, M_ref, 4)
    # response = frequency_response_analysis_with_motor(
    #     K_red=K_ref,
    #     M_red=M_ref,
    #     C_re rd=C_ref,
    #     node_idx=-2,
    #     motor_position=motor_position,
    #     motor_force_amplitude=motor_force_amplitude,
    #     fixed_dofs=fixed_dofs,
    #     total_nodes=n_ref
    # )

    print(f"Addition of 15750 N/m Spring at Motor")
    spring_k = 15748
    spring_n = 38
    n_ref+=1
    fixed_dofs = [0, 1, 256,257]
    K_og, M_og = assemble_global_matrices(n_ref, elems_ref, E, I, rho, A, L_ref)
    K_og = add_spring_global_k(K_og, M_og,  spring_k, spring_n, elems_ref)
    K_ref, M_ref = apply_boundary_conditions(K_og, M_og, fixed_dofs)
    freqs_ref = solve_natural_frequencies(K_ref, M_ref, 4)
    response = frequency_response_analysis_with_motor_modified(
        K_red=K_ref,
        M_red=M_ref,
        C_red=C_ref,
        node_idx=-2,
        motor_position=motor_position,
        motor_force_amplitude=motor_force_amplitude,
        fixed_dofs=fixed_dofs,
        total_nodes=n_ref
    )


if __name__ == "__main__":
    run_analysis()
