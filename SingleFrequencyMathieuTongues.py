import cupy as cp
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

def omega_k(k, lmda):
    """
    Calculates the natural frequency (Bogoliubov dispersion) of the BEC mode.
    Physics Note: This value directly dictates the 'a' (stability) parameter 
    in the reduced Mathieu equation representing the quantum fluid's fluctuations.
    """
    return k * cp.sqrt(k * k * lmda * lmda + 2 * lmda)

def slope_mathieu(xi, u, a, q_alpha):
    """
    Calculates the spatial/temporal derivatives for the RK4 integration step.
    This implements the canonical single-frequency Mathieu equation:
    d^2u/d(xi)^2 + [a - 2q*cos(2*xi)]u = 0
    
    Because this receives 2D CuPy matrices for 'a' and 'q_alpha', this function 
    automatically broadcasts and computes slopes for millions of points instantly.
    """
    # Monochromatic driving force
    coeff = a - 2 * q_alpha * cp.cos(2 * xi)
    
    # Break 2nd-order ODE into two 1st-order ODEs (velocity and acceleration)
    du0 = u[1]               # Velocity
    du1 = -coeff * u[0]      # Acceleration
    
    return cp.stack([du0, du1], axis=0)

def step_rk4(h, x, y, a, q_alpha):
    """
    4th-Order Runge-Kutta (RK4) Integration step on the GPU.
    Evaluates the slope at four discrete points to achieve highly stable O(h^4) accuracy,
    which is critical for building a precise Monodromy matrix.
    """
    k1 = h * slope_mathieu(x, y, a, q_alpha)
    k2 = h * slope_mathieu(x + 0.5 * h, y + 0.5 * k1, a, q_alpha)
    k3 = h * slope_mathieu(x + 0.5 * h, y + 0.5 * k2, a, q_alpha)
    k4 = h * slope_mathieu(x + h, y + k3, a, q_alpha)
    
    # Return the weighted average for the final time step
    return y + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

def get_stability_matrix_gpu_fast(k, omega_range, alpha_range=(0.0, 0.5), 
                                  omega_res=5000, alpha_res=800, n_steps=500):
    """
    FULLY VECTORIZED GPU SOLVER.
    Calculates the entire high-resolution grid simultaneously to eliminate CPU bottlenecks.
    """
    lmda = 2 * cp.pi / 2000
    
    # 1. Define 1D grids on CPU for Frequency and Amplitude
    omega_vals_cpu = np.linspace(omega_range[0], omega_range[1], omega_res)
    alpha_vals_cpu = np.linspace(alpha_range[0], alpha_range[1], alpha_res)
    
    # 2. Transfer grids to GPU and reshape for 2D broadcasting
    # This matrix multiplication is the secret to removing the slow CPU 'for' loops!
    omega_2d = cp.array(omega_vals_cpu).reshape(1, -1) # Shape: (1, 5000)
    alpha_2d = cp.array(alpha_vals_cpu).reshape(-1, 1) # Shape: (800, 1)
    
    # 3. Precompute Mathieu parameters 'a' and 'q' natively as 2D matrices
    Om_k = omega_k(k, lmda)
    a_vals = (4 * Om_k**2) / (omega_2d**2)
    q_base = -4 * lmda * k**2 / (omega_2d**2)
    q_alpha = q_base * alpha_2d # The GPU automatically expands this to (800 x 5000)
    
    # Integration step over one period (T = pi)
    xi_step = cp.pi / n_steps
    xi = 0.0
    
    # 4. Initialize the fundamental matrices (u and v) for Floquet Theory
    # We initialize 4 Million points at once in VRAM
    u0 = cp.ones((alpha_res, omega_res), dtype=cp.float64)
    u1 = cp.zeros((alpha_res, omega_res), dtype=cp.float64)
    u = cp.stack([u0, u1], axis=0) # Corresponds to initial state [1, 0]^T
    
    v0 = cp.zeros((alpha_res, omega_res), dtype=cp.float64)
    v1 = cp.ones((alpha_res, omega_res), dtype=cp.float64)
    v = cp.stack([v0, v1], axis=0) # Corresponds to initial state [0, 1]^T
    
    # 5. Integrate over one period. The loop is strictly for the 500 time steps.
    for _ in tqdm(range(n_steps), desc=f"GPU Vector Compute (k={k})"):
        u = step_rk4(xi_step, xi, u, a_vals, q_alpha)
        v = step_rk4(xi_step, xi, v, a_vals, q_alpha)
        xi += xi_step
        
    # 6. Calculate Floquet Trace (Trace of the Monodromy Matrix = u_1(pi) + v_2(pi))
    trace = u[0] + v[1]
    
    # 7. GPU Boolean evaluation for stability (|Trace| > 2 indicates Faraday pattern formation)
    is_unstable = (cp.abs(trace) > 2.0) | cp.isnan(trace) | cp.isinf(trace)
    
    # Transfer the final boolean image mask back to the CPU memory
    stability_matrix = cp.asnumpy(is_unstable)
    
    return omega_vals_cpu, alpha_vals_cpu, stability_matrix

if __name__ == "__main__":
    # Simulate three distinct spatial modes side-by-side
    k_values = [10, 50, 60]
    lmda = 2 * np.pi / 2000
    
    # Prepare a wide, publication-ready figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    
    for k_val, ax in zip(k_values, axes):
        Om_k = omega_k(k_val, lmda)
        # Dynamically set the x-axis maximum based on the primary resonance location
        dynamic_omega_max = max(5.0, 2.5 * float(Om_k.get() if hasattr(Om_k, 'get') else Om_k)) 
        dynamic_range = (0.01, dynamic_omega_max)
        
        # Call the ultra-fast vectorized solver
        omega, alpha, stab_matrix = get_stability_matrix_gpu_fast(k=k_val, omega_range=dynamic_range)
        
        # Plot the resonance mask
        contour = ax.contourf(omega, alpha, stab_matrix, cmap='Greys', levels=[0, 0.5, 1.0], antialiased=True)
        
        # Formatting
        ax.set_title(f"Mode $k = {k_val}$", fontsize=16, fontweight='bold')
        ax.set_xlabel(r"Driving Frequency $\omega_D$", fontsize=14)
        if k_val == k_values[0]:
            ax.set_ylabel(r"Modulation Amplitude $\alpha$", fontsize=14)

    # Shared colorbar configuration
    cbar = fig.colorbar(contour, ax=axes.ravel().tolist(), ticks=[0.25, 0.75], aspect=30, pad=0.02)
    cbar.ax.set_yticklabels(['Stable (0)', 'Unstable (1)'], fontsize=12)
    cbar.set_label("Instability", rotation=270, labelpad=25, fontsize=14)

    plt.suptitle("High-Resolution Mathieu Resonance Tongues Comparison", fontsize=20, fontweight='bold')

    output_filename = "monochromatic_tongue.png"
    plt.savefig(output_filename, dpi=600, bbox_inches='tight', facecolor='white')
    print(f"\nAnalysis sucessfully completed! and saved as '{output_filename}'")
    
    plt.show()