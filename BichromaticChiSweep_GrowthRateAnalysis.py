import cupy as cp
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

def omega_k(k, lmda):
    """Calculates the natural vibrating frequency of the specific spatial mode (k)."""
    return k * cp.sqrt(k * k * lmda * lmda + 2 * lmda)

def get_trace_vectorized(a, q, chi_rad, m, n_steps=1000):
    """
    Highly optimized, generalized RK4 solver that calculates the Monodromy Matrix trace.
    It automatically broadcasts across scalars, 1D arrays, or 2D grids of parameters.
    """
    a, q, chi_rad = cp.broadcast_arrays(a, q, chi_rad)
    shape = a.shape

    xi_step = cp.pi / n_steps
    xi = 0.0

    # Initialize fundamental basis solutions: u=[1,0] and v=[0,1]
    shape = a.shape
    u = cp.stack([cp.ones(shape, dtype=cp.float64), cp.zeros(shape, dtype=cp.float64)], axis=0)
    v = cp.stack([cp.zeros(shape, dtype=cp.float64), cp.ones(shape, dtype=cp.float64)], axis=0)

    def slope(x, y):
        """Instantaneous slope for the generalized bichromatic Mathieu equation."""
        drive = cp.cos(chi_rad) * cp.cos(2 * x) + cp.sin(chi_rad) * cp.cos(m * 2 * x)
        coeff = a - 2 * q * drive
        return cp.stack([y[1], -coeff * y[0]], axis=0)

    def rk4_step(h, x, y):
        """Standard 4th-Order Runge Kutta step."""
        k1 = h * slope(x, y)
        k2 = h * slope(x + 0.5 * h, y + 0.5 * k1)
        k3 = h * slope(x + 0.5 * h, y + 0.5 * k2)
        k4 = h * slope(x + h, y + k3)
        return y + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

    # Integrate over exactly one driving period (pi in scaled time)
    for _ in range(n_steps):
        u = rk4_step(xi_step, xi, u)
        v = rk4_step(xi_step, xi, v)
        xi += xi_step

    # The trace of the Monodromy matrix determines Floquet stability
    trace = u[0] + v[1]
    return trace

def generate_5_panel_chi_sweep(m_ratio, k_val=10, omega_res=1500, alpha_res=500):
    """Generates the 1x5 subplot tracking the transition from chi=0 to chi=90."""
    print(f"\nGenerating 5-Panel Chi Sweep for m={m_ratio}, k={k_val}...")
    chi_angles = [0, 30, 45, 60, 90]
    
    lmda = 2 * np.pi / 2000
    Om_k = omega_k(k_val, lmda)
    om_max = max(5.0, 2.5 * float(Om_k.get() if hasattr(Om_k, 'get') else Om_k))
    
    # Create 2D parameter space
    omega_vals = np.linspace(0.01, om_max, omega_res)
    alpha_vals = np.linspace(0.0, 0.5, alpha_res)
    
    omega_2d = cp.array(omega_vals).reshape(1, -1)   
    alpha_2d = cp.array(alpha_vals).reshape(-1, 1)   
    
    # Convert parameters to standard Mathieu a and q
    a_vals = (4 * Om_k**2) / (omega_2d**2)
    q_vals = (-4 * lmda * k_val**2 / (omega_2d**2)) * alpha_2d  
    
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5), constrained_layout=True)
    
    for ax, chi in tqdm(zip(axes, chi_angles), total=len(chi_angles), desc=f"Scanning Angles (m={m_ratio})"):
        chi_rad = np.radians(chi)
        
        # Calculate trace via RK4
        trace = get_trace_vectorized(a_vals, q_vals, chi_rad, m=m_ratio, n_steps=600)
        
        # Boolean mask for instability (|Trace| > 2)
        is_unstable = (cp.abs(trace) > 2.0) | cp.isnan(trace) | cp.isinf(trace)
        stab_matrix = cp.asnumpy(is_unstable)
        
        # Render perfectly matching aesthetics
        ax.contourf(omega_vals, alpha_vals, stab_matrix, cmap='Greys', levels=[0, 0.5, 1.0], antialiased=True)
        ax.set_title(rf"$\chi = {chi}^\circ$", fontsize=18, fontweight='bold')
        ax.set_xlabel(r"Driving Frequency $\omega_D$", fontsize=14)
        
        if chi == 0:
            ax.set_ylabel(r"Modulation Amplitude $\alpha$", fontsize=14)
        else:
            ax.set_yticks([]) # Clean up interior y-axes to match reference styling
            
    plt.suptitle(rf"Stability Evolution vs Mixing Angle (Ratio 1:{m_ratio}, $k={k_val}$)", fontsize=22, fontweight='bold')
    out_name = f"chi_sweep_m{m_ratio}_k{k_val}.png"
    plt.savefig(out_name, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_name}")

def get_floquet_growth_rate_line(k, omega_d, alpha_val, m_ratio, chi_res=300):
    """
    Calculates the exact Floquet growth rate (sigma) across a continuous 1D sweep 
    of the mixing angle (chi) for a specifically targeted resonance frequency.
    """
    lmda = 2 * cp.pi / 2000
    Om_k = omega_k(k, lmda)
    
    chi_deg = np.linspace(0, 90, chi_res)
    chi_rad = cp.array(np.radians(chi_deg))
    
    # Physics parameters are locked for a specific point in the (omega, alpha) grid
    a_val = (4 * Om_k**2) / (omega_d**2)
    q_val = (-4 * lmda * k**2 / (omega_d**2)) * alpha_val
    
    # Run the exact same RK4 engine across the 1D chi array
    trace = get_trace_vectorized(a_val, q_val, chi_rad, m=m_ratio, n_steps=1000)
    
    # Calculate Growth Rate: sigma = (1/pi) * ln( |Tr/2| + sqrt((Tr/2)^2 - 1) )
    abs_trace_half = cp.abs(trace) / 2.0
    
    # Clip values < 1 to 1.0. If |Tr| <= 2, it is stable, meaning 0 exponential growth.
    abs_trace_half_clipped = cp.clip(abs_trace_half, 1.0, None)
    
    max_eigenvalue = abs_trace_half_clipped + cp.sqrt(abs_trace_half_clipped**2 - 1.0)
    sigma = (1.0 / cp.pi) * cp.log(max_eigenvalue)
    
    return chi_deg, cp.asnumpy(sigma)

def generate_quantitative_gain_transfer_plot(k_val=10, alpha_fix=0.45):
    """Generates the definitive mathematical proof of parametric gain transfer (Line graph)."""
    print(f"\nCalculating Growth Rates for Gain Transfer Plot...")
    lmda = 2 * np.pi / 2000
    Om_k = float(omega_k(k_val, lmda).get() if hasattr(omega_k(k_val, lmda), 'get') else omega_k(k_val, lmda))
    
    # Isolate the exact theoretical resonance driving frequencies
    w_primary = 2 * Om_k
    w_secondary_m2 = Om_k          # Secondary resonance for m=2
    w_tertiary_m3 = 2 * Om_k / 3   # Tertiary resonance for m=3
    
    # Extract growth rates for m=2 (Primary vs Secondary)
    chi_ax, sig_prim_m2 = get_floquet_growth_rate_line(k_val, w_primary, alpha_fix, m_ratio=2)
    _, sig_sec_m2 = get_floquet_growth_rate_line(k_val, w_secondary_m2, alpha_fix, m_ratio=2)
    
    # Extract growth rates for m=3 (Primary vs Tertiary)
    _, sig_prim_m3 = get_floquet_growth_rate_line(k_val, w_primary, alpha_fix, m_ratio=3)
    _, sig_tert_m3 = get_floquet_growth_rate_line(k_val, w_tertiary_m3, alpha_fix, m_ratio=3)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    
    # Panel 1: m=2
    ax1.plot(chi_ax, sig_prim_m2, color='crimson', linewidth=2.5, label=rf"Primary ($\omega_D = 2\omega_k$)")
    ax1.plot(chi_ax, sig_sec_m2, color='forestgreen', linewidth=2.5, label=rf"Secondary ($\omega_D = \omega_k$)")
    ax1.set_title(rf"Parametric Gain Transfer (Ratio 1:2, $\alpha = {alpha_fix}$)", fontsize=15, fontweight='bold')
    ax1.set_xlabel(r"Mixing Angle $\chi$ (Degrees)", fontsize=13)
    ax1.set_ylabel(r"Floquet Growth Rate $\sigma$", fontsize=13)
    ax1.set_xlim(0, 90)
    ax1.set_ylim(bottom=0)
    ax1.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='best', fontsize=12)
    
    # Panel 2: m=3
    ax2.plot(chi_ax, sig_prim_m3, color='crimson', linewidth=2.5, label=rf"Primary ($\omega_D = 2\omega_k$)")
    ax2.plot(chi_ax, sig_tert_m3, color='royalblue', linewidth=2.5, label=rf"Tertiary ($\omega_D = 2\omega_k/3$)")
    ax2.set_title(rf"Parametric Gain Transfer (Ratio 1:3, $\alpha = {alpha_fix}$)", fontsize=15, fontweight='bold')
    ax2.set_xlabel(r"Mixing Angle $\chi$ (Degrees)", fontsize=13)
    ax2.set_xlim(0, 90)
    ax2.set_ylim(bottom=0)
    ax2.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='best', fontsize=12)

    out_name = "floquet_growth_transfer.png"
    plt.savefig(out_name, dpi=400, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_name}")

if __name__ == "__main__":
    print("Initiating Mixing Angle (Chi) Parameter Study...")
    
    # 1. Map the continuous transitions visually
    generate_5_panel_chi_sweep(m_ratio=2, k_val=10)
    generate_5_panel_chi_sweep(m_ratio=3, k_val=10)
    
    # 2. Prove the gain transfer quantitatively
    generate_quantitative_gain_transfer_plot(k_val=10, alpha_fix=0.45)
    
    print("\nAnalysis successfully completed!")