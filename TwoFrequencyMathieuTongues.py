import cupy as cp
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

def omega_k(k, lmda):
    """
    Calculates the natural Bogoliubov dispersion frequency of the BEC mode.
    This value determines the baseline positioning of the resonance tongues.
    """
    return k * cp.sqrt(k * k * lmda * lmda + 2 * lmda)

def slope_mathieu_bichromatic(xi, u, a, q_alpha, chi_rad, m):
    """
    Derivatives function for the 4th-Order Runge-Kutta step.
    Implements the full bichromatic driving potential:
    Drive = cos(chi)*cos(2*xi) + sin(chi)*cos(m*2*xi)
    """
    # Vectorized computation of the combined driving force on the GPU grid
    drive = cp.cos(chi_rad) * cp.cos(2 * xi) + cp.sin(chi_rad) * cp.cos(m * 2 * xi)
    
    coeff = a - 2 * q_alpha * drive
    
    # State variables breakdown: u[0] is displacement, u[1] is velocity
    du0 = u[1]
    du1 = -coeff * u[0]
    
    return cp.stack([du0, du1], axis=0)

def step_rk4_bichromatic(h, x, y, a, q_alpha, chi_rad, m):
    """
    4th Order Runge-Kutta numerical integration scheme.
    Samples four intermediate localized slopes to preserve symplectic conservation 
    and maintain O(h^4) local error bounds over the periodic drive.
    """
    k1 = h * slope_mathieu_bichromatic(x, y, a, q_alpha, chi_rad, m)
    k2 = h * slope_mathieu_bichromatic(x + 0.5 * h, y + 0.5 * k1, a, q_alpha, chi_rad, m)
    k3 = h * slope_mathieu_bichromatic(x + 0.5 * h, y + 0.5 * k2, a, q_alpha, chi_rad, m)
    k4 = h * slope_mathieu_bichromatic(x + h, y + k3, a, q_alpha, chi_rad, m)
    return y + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

def get_bichromatic_stability_matrix_fast(k, omega_range, alpha_range, chi_deg, m, 
                                          omega_res=5000, alpha_res=800, n_steps=500):
    """
    Vectorized GPU matrix solver. 
    Maps out the entire 5000x800 parameter space simultaneously by memory-broadcasting
    1D spatial parameters into high-dimensional 2D tensor spaces.
    """
    lmda = 2 * cp.pi / 2000
    chi_rad = np.radians(chi_deg) 
    
    # Initialize 1D coordinate axes arrays
    omega_vals_cpu = np.linspace(omega_range[0], omega_range[1], omega_res)
    alpha_vals_cpu = np.linspace(alpha_range[0], alpha_range[1], alpha_res)
    
    # Reshape vectors to force a 2D matrix broadcasting plane on the GPU device memory
    omega_2d = cp.array(omega_vals_cpu).reshape(1, -1)   
    alpha_2d = cp.array(alpha_vals_cpu).reshape(-1, 1)   
    
    # Precompute internal Mathieu parameter maps
    Om_k = omega_k(k, lmda)
    a_vals = (4 * Om_k**2) / (omega_2d**2)
    q_base = -4 * lmda * k**2 / (omega_2d**2)
    q_alpha = q_base * alpha_2d  
    
    xi_step = cp.pi / n_steps
    xi = 0.0
    
    # Construct fundamental basis solution arrays for global Floquet mapping
    u0 = cp.ones((alpha_res, omega_res), dtype=cp.float64)
    u1 = cp.zeros((alpha_res, omega_res), dtype=cp.float64)
    u = cp.stack([u0, u1], axis=0)
    
    v0 = cp.zeros((alpha_res, omega_res), dtype=cp.float64)
    v1 = cp.ones((alpha_res, omega_res), dtype=cp.float64)
    v = cp.stack([v0, v1], axis=0)
    
    # Core time-marching numerical routine
    for _ in range(n_steps):
        u = step_rk4_bichromatic(xi_step, xi, u, a_vals, q_alpha, chi_rad, m)
        v = step_rk4_bichromatic(xi_step, xi, v, a_vals, q_alpha, chi_rad, m)
        xi += xi_step
        
    # Extract the trace of the calculated terminal Monodromy Matrix
    trace = u[0] + v[1]
    
    # Apply stable trace boundaries condition (|Tr| > 2 signals exponential chaos/gain)
    is_unstable = (cp.abs(trace) > 2.0) | cp.isnan(trace) | cp.isinf(trace)
    
    return omega_vals_cpu, alpha_vals_cpu, cp.asnumpy(is_unstable)

if __name__ == "__main__":
    # Spatial mode selection configurations
    k_values = [10, 50, 60]
    lmda = 2 * np.pi / 2000
    
    # The mixing parameter value is fixed at 45° to provide equal balanced driving
    fixed_chi = 45      
    
    # Array of the multipliers we want to evaluate independently
    frequency_multipliers = [2, 3]
    
    # Execute a clean visual scan looping over each specific multiplier
    for m_ratio in frequency_multipliers:
        print(f"\nEvaluating Bichromatic Stability Mapping for Multiplier ratio m = {m_ratio}...")
        
        # Initialize a unique 3-panel figure environment for the current m loop
        fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
        
        for ax, k_val in tqdm(zip(axes, k_values), total=len(k_values), desc=f"Scanning modes for m={m_ratio}"):
            Om_k = omega_k(k_val, lmda)
            
            # Formulate local coordinate window dimensions based on the natural frequency bounds
            dynamic_omega_max = max(5.0, 2.5 * float(Om_k.get() if hasattr(Om_k, 'get') else Om_k)) 
            dynamic_range = (0.01, dynamic_omega_max)
            
            # Execute calculation via GPU parallel architecture blocks
            omega, alpha, stab_matrix = get_bichromatic_stability_matrix_fast(
                k=k_val, omega_range=dynamic_range, alpha_range=(0.0, 0.5), 
                chi_deg=fixed_chi, m=m_ratio, omega_res=5000, alpha_res=800
            )
            
            # Map values to localized contour spaces
            contour = ax.contourf(omega, alpha, stab_matrix, cmap='Greys', levels=[0, 0.5, 1.0], antialiased=True)
            ax.set_title(rf"Mode $k = {k_val}$", fontsize=16, fontweight='bold')
            ax.set_xlabel(r"Driving Frequency $\omega_D$", fontsize=14)
            
            if k_val == k_values[0]:
                ax.set_ylabel(r"Modulation Amplitude $\alpha$", fontsize=14)

        # Apply structural formatting details to the current figure handles
        cbar = fig.colorbar(contour, ax=axes.ravel().tolist(), ticks=[0.25, 0.75], aspect=30, pad=0.02)
        cbar.ax.set_yticklabels(['Stable (0)', 'Unstable (1)'], fontsize=12)
        cbar.set_label("Instability Status", rotation=270, labelpad=25, fontsize=14)

        plt.suptitle(rf"Bichromatic Resonance Mapping (Ratio 1:{m_ratio}, $\chi = {fixed_chi}^\circ$)", 
                     fontsize=20, fontweight='bold')

        # Dynamically label the image assets uniquely so no overwriting occurs
        output_filename = f"bichromatic_modes_m{m_ratio}.png"
        plt.savefig(output_filename, dpi=600, bbox_inches='tight', facecolor='white')
        print(f"Success! 3-Panel graphical mask saved as '{output_filename}'")
        
        # Display each individual plot cleanly inside your console runtime
        plt.show()