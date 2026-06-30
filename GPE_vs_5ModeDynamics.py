import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.fft import fft, fftfreq
import os
from tqdm import tqdm

# ==========================================
# UNIVERSAL PHYSICS PARAMETERS
# ==========================================
LAMBDA = 2 * np.pi / 2000
EPSILON = 0.01 
ALPHA = 0.09
N_GRID = 1024
DT = 0.005         # Fast internal TSSP integration step
SAVE_DT = 0.02     # Ultra-high density sampling for perfect smoothness
DATA_FILE = "chapter5_simulation_data.npz"

# ==========================================
# 1. CORE SIMULATION ENGINES
# ==========================================

def five_mode_derivatives(t, y, k_mode, alpha, chi_rad, w_D, m):
    """Computes the exact time derivatives for the 5-mode truncated Hamiltonian."""
    rho_k, rho_2k, phi_k, phi_2k = y
    
    rho_0 = 1.0 - 2.0 * rho_k - 2.0 * rho_2k
    rho_2k_safe = max(rho_2k, 1e-15)
    rho_0_safe = max(rho_0, 1e-15)
    
    A = np.sqrt(rho_0_safe / rho_2k_safe) - 2.0 * np.sqrt(rho_2k_safe / rho_0_safe)
    g_t = 1.0 + alpha * (np.cos(chi_rad) * np.cos(w_D * t) + np.sin(chi_rad) * np.cos(m * w_D * t))
    
    d_rho_k = 2 * g_t * rho_k * (
        rho_0 * np.sin(phi_k) + 
        2 * rho_2k * np.sin(phi_k - phi_2k) + 
        2 * np.sqrt(rho_0_safe * rho_2k_safe) * np.sin(phi_k - phi_2k/2)
    )
    
    d_rho_2k = 2 * g_t * (
        rho_0 * rho_2k * np.sin(phi_2k) + 
        2 * rho_k * np.sqrt(rho_0_safe * rho_2k_safe) * np.sin(phi_2k/2) + 
        2 * rho_2k * rho_k * np.sin(phi_2k - phi_k) + 
        rho_k * np.sqrt(rho_0_safe * rho_2k_safe) * np.sin(phi_2k/2 - phi_k)
    )
    
    d_phi_k = 2 * LAMBDA * k_mode**2 + 2 * g_t * (rho_0 - rho_k) + 2 * g_t * (
        (rho_0 - 2*rho_k) * np.cos(phi_k) + 
        2 * rho_2k * (np.cos(phi_2k - phi_k) - np.cos(phi_2k)) + 
        4 * (rho_0 - rho_k) * np.sqrt(rho_2k_safe/rho_0_safe) * np.cos(phi_2k/2) + 
        2 * (rho_0 - rho_k) * np.sqrt(rho_2k_safe/rho_0_safe) * np.cos(phi_k - phi_2k/2)
    )
    
    d_phi_2k = 8 * LAMBDA * k_mode**2 + 2 * g_t * (rho_0 - rho_2k) + 2 * g_t * (
        (rho_0 - 2*rho_2k) * np.cos(phi_2k) + 
        2 * rho_k * (np.cos(phi_2k - phi_k) - np.cos(phi_k)) + 
        2 * A * rho_k * np.cos(phi_2k/2) + 
        A * rho_k * np.cos(phi_k - phi_2k/2)
    )
    return [d_rho_k, d_rho_2k, d_phi_k, d_phi_2k]

def run_unified_simulation(m, chi_deg, k_mode, w_D, t_final, panel_id):
    """Runs BOTH the exact GPE and the 5-Mode ODE and extracts phase/population data."""
    steps = int(t_final / DT)
    save_interval = max(1, int(SAVE_DT / DT)) 
    chi_rad = np.radians(chi_deg)
    
    # Setup GPE Grid
    theta = np.linspace(0, 2*np.pi, N_GRID, endpoint=False)
    k_vec = fftfreq(N_GRID) * N_GRID
    idx_0 = np.where(k_vec == 0)[0][0]
    idx_k = np.where(k_vec == k_mode)[0][0]
    idx_2k = np.where(k_vec == 2 * k_mode)[0][0]
    exp_K = np.exp(-1j * LAMBDA * (k_vec**2) * DT)
    
    # Exact Analytical Initial State
    psi = (1.0 + EPSILON * np.cos(k_mode * theta)) / np.sqrt(2 * np.pi)
    psi = psi.astype(np.complex128)
    psi /= np.sqrt(np.sum(np.abs(psi)**2) * (2 * np.pi / N_GRID)) 
    
    # Vectorized temporal pre-computation
    t_arr = np.arange(steps) * DT
    t_mid1, t_mid2 = t_arr + DT / 4.0, t_arr + 3.0 * DT / 4.0
    g_mid1 = 1.0 + ALPHA * (np.cos(chi_rad) * np.cos(w_D * t_mid1) + np.sin(chi_rad) * np.cos(m * w_D * t_mid1))
    g_mid2 = 1.0 + ALPHA * (np.cos(chi_rad) * np.cos(w_D * t_mid2) + np.sin(chi_rad) * np.cos(m * w_D * t_mid2))
    phase_mult1, phase_mult2 = -1j * np.pi * DT * g_mid1, -1j * np.pi * DT * g_mid2
    
    time_eval, gpe_rho_k, gpe_rho_2k = [], [], []
    gpe_phi_k, gpe_phi_2k = [], []

    for step in tqdm(range(steps), desc=f"Panel {panel_id} GPE"):
        if step % save_interval == 0:
            c_k_arr = fft(psi) * np.sqrt(2 * np.pi) / N_GRID
            
            pop_0 = np.abs(c_k_arr[idx_0])**2
            pop_k = np.abs(c_k_arr[idx_k])**2
            pop_2k = np.abs(c_k_arr[idx_2k])**2
            
            # Phase extraction matching analytical definitions
            ang_0 = np.unwrap(np.angle(c_k_arr))[idx_0]
            ang_k = np.unwrap(np.angle(c_k_arr))[idx_k]
            ang_2k = np.unwrap(np.angle(c_k_arr))[idx_2k]
            
            phi_k_val = 2 * ang_0 - 2 * ang_k
            phi_2k_val = 2 * ang_0 - 2 * ang_2k
            
            time_eval.append(t_arr[step])
            gpe_rho_k.append(pop_k)
            gpe_rho_2k.append(pop_2k)
            gpe_phi_k.append(phi_k_val)
            gpe_phi_2k.append(phi_2k_val)
            
        # TSSP Evolution
        density = psi.real**2 + psi.imag**2
        psi *= np.exp(phase_mult1[step] * density)
        psi = np.fft.ifft(fft(psi) * exp_K)
        density = psi.real**2 + psi.imag**2
        psi *= np.exp(phase_mult2[step] * density)

    # ODE Evolution (Initialized EXACTLY from GPE starting point)
    rho_k_0 = gpe_rho_k[0]
    y0 = [rho_k_0, 1e-15, 0.0, 0.0]
    
    print(f"Panel {panel_id} ODEs...")
    ode_sol = solve_ivp(
        five_mode_derivatives, [0, t_final], y0, t_eval=time_eval, 
        args=(k_mode, ALPHA, chi_rad, w_D, m), method='Radau', rtol=1e-9, atol=1e-11
    )
    
    return {
        'time': np.array(time_eval),
        'gpe_rho_k': np.array(gpe_rho_k), 'gpe_rho_2k': np.array(gpe_rho_2k),
        'ode_rho_k': ode_sol.y[0], 'ode_rho_2k': ode_sol.y[1],
        'ode_phi_k': ode_sol.y[2], 'gpe_phi_k': np.array(gpe_phi_k)
    }

# ==========================================
# 2. DATA GENERATION AND SAVING
# ==========================================

def generate_and_save_data():
    """Generates all 8 panels of data and saves to disk."""
    if os.path.exists(DATA_FILE):
        print(f"Dataset '{DATA_FILE}' already exists. Skipping simulation step.")
        return
        
    print("Initiating full dataset generation...")
    configs = [
        {'id': 'a', 'm': 2, 'chi': 30, 'k': 20, 'w_D': 2.03, 'T': 1400},
        {'id': 'b', 'm': 2, 'chi': 60, 'k': 20, 'w_D': 2.03, 'T': 1400},
        {'id': 'c', 'm': 3, 'chi': 30, 'k': 20, 'w_D': 1.34, 'T': 1400},
        {'id': 'd', 'm': 3, 'chi': 60, 'k': 20, 'w_D': 1.34, 'T': 1400},
        {'id': 'e', 'm': 2, 'chi': 30, 'k': 50, 'w_D': 8.79, 'T': 1200},
        {'id': 'f', 'm': 2, 'chi': 60, 'k': 50, 'w_D': 8.79, 'T': 1200},
        {'id': 'g', 'm': 3, 'chi': 30, 'k': 50, 'w_D': 5.86, 'T': 1200},
        {'id': 'h', 'm': 3, 'chi': 60, 'k': 50, 'w_D': 5.86, 'T': 1200}
    ]
    
    results = {}
    for cfg in configs:
        data = run_unified_simulation(cfg['m'], cfg['chi'], cfg['k'], cfg['w_D'], cfg['T'], cfg['id'])
        for key, val in data.items():
            results[f"{cfg['id']}_{key}"] = val
            
    np.savez_compressed(DATA_FILE, **results)
    print(f"Dataset successfully saved to '{DATA_FILE}'. Size: ~{os.path.getsize(DATA_FILE)/1e6:.2f} MB")

# ==========================================
# 3. HIGH-RESOLUTION PUBLICATION PLOTTING
# ==========================================

def plot_figure_7_temporal():
    print("Plotting: Temporal Dynamics...")
    dataset = np.load(DATA_FILE)
    
    # Colors matching the physical review paper aesthetic
    c_gpe = '#5C4A72'    # Muted Purple, plotted solidly
    c_ode = '#F4A582'    # Soft Orange, plotted over top
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharey='row', sharex='row', constrained_layout=True)
    panel_ids = [['a', 'b', 'c', 'd'], ['e', 'f', 'g', 'h']]
    chi_vals = [30, 60, 30, 60]
    
    for row in range(2):
        for col in range(4):
            pid = panel_ids[row][col]
            ax = axes[row, col]
            
            t = dataset[f'{pid}_time']
            gpe_k = dataset[f'{pid}_gpe_rho_k']
            ode_k = dataset[f'{pid}_ode_rho_k']
            
            # Use rasterized=True to keep vector PDFs small while looking perfect
            ax.plot(t, gpe_k, color=c_gpe, linewidth=1.5, label='GPE Results', zorder=1, rasterized=True)
            ax.plot(t, ode_k, color=c_ode, linewidth=1.2, label='5 Mode Approx.', zorder=2, rasterized=True)
            
            # Panel Label inside plot
            ax.text(0.05, 0.88, f"({pid})", transform=ax.transAxes, fontsize=15, fontweight='bold')
            
            # Row-specific formatting
            if row == 0:
                ax.set_ylim(0, 0.06)
                ax.set_title(rf"$\chi = {chi_vals[col]}^\circ$", fontsize=16)
                ax.set_xticks([0, 350, 700, 1050, 1400])
                if col == 0:
                    ax.set_ylabel(r"$\rho_{20}(t)$", fontsize=16)
                    # Force legend order to match paper
                    handles, labels = ax.get_legend_handles_labels()
                    ax.legend([handles[1], handles[0]], [labels[1], labels[0]], loc='upper right', fontsize=12, framealpha=1.0)
            else:
                ax.set_ylim(0, 0.04)
                ax.set_xlabel(r"$t$", fontsize=16)
                ax.set_xticks([0, 200, 400, 600, 800, 1000, 1200])
                if col == 0:
                    ax.set_ylabel(r"$\rho_{50}(t)$", fontsize=16)
            
            ax.tick_params(axis='both', which='major', labelsize=12)

    plt.savefig("five_mode_vs_gpe_fig7_HighRes.pdf", dpi=600)
    plt.savefig("five_mode_vs_gpe_fig7_HighRes.png", dpi=600, facecolor='white')
    plt.close()
    print("Saved: five_mode_vs_gpe_fig7_HighRes.pdf/png")

def plot_figure_8_phase_space():
    print("Plotting: Phase Space Dynamics...")
    dataset = np.load(DATA_FILE)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharey='row', sharex=True, constrained_layout=True)
    panel_ids = [['e', 'f', 'g', 'h'], ['e', 'f', 'g', 'h']] # Using k=50 (bottom row) data
    chi_vals = [30, 60, 30, 60]
    wD_vals = [8.79, 8.79, 5.86, 5.86]
    m_vals = [2, 2, 3, 3]
    
    # 5-Mode (Top Row) vs GPE (Bottom Row)
    for row in range(2):
        for col in range(4):
            pid = panel_ids[row][col]
            ax = axes[row, col]
            
            t = dataset[f'{pid}_time']
            wD = wD_vals[col]
            m = m_vals[col]
            
            if row == 0: # 5-Mode Approximation
                rho = dataset[f'{pid}_ode_rho_k']
                phi = dataset[f'{pid}_ode_phi_k']
                # Tilde Phi = Phi_k - m*wD*t
                tilde_phi = (phi - m * wD * t) / np.pi
                tilde_phi = (tilde_phi + 1) % 2 - 1 # Wrap between -1 and 1
                
                # To plot closed orbits with continuous color mapping
                ax.scatter(tilde_phi, rho, c=t, cmap='viridis', s=0.5, rasterized=True)
                ax.text(0.05, 0.88, f"({chr(97 + col)}1)", transform=ax.transAxes, fontsize=14)
                ax.set_title(rf"$\chi = {chi_vals[col]}^\circ$", fontsize=16)
                
            else: # GPE Results
                rho = dataset[f'{pid}_gpe_rho_k']
                phi = dataset[f'{pid}_gpe_phi_k']
                tilde_phi = (phi - m * wD * t) / np.pi
                tilde_phi = (tilde_phi + 1) % 2 - 1
                
                ax.scatter(tilde_phi, rho, c=t, cmap='viridis', s=0.5, rasterized=True)
                ax.text(0.05, 0.88, f"({chr(97 + col)}2)", transform=ax.transAxes, fontsize=14)
                ax.set_xlabel(r"$\tilde{\phi}/\pi$", fontsize=16)
                
            ax.set_xlim(-1.0, 1.0)
            ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
            ax.set_ylim(0, 0.15)
            
            if col == 0:
                ax.set_ylabel(r"$\rho_{50}(t)$", fontsize=16)

    plt.savefig("five_mode_phase_space_fig8_HighRes.pdf", dpi=600)
    plt.savefig("five_mode_phase_space_fig8_HighRes.png", dpi=600, facecolor='white')
    plt.close()
    print("Saved: five_mode_phase_space_fig8_HighRes.pdf/png")

def plot_detailed_2panel():
    print("Plotting Detailed 2-Panel View...")
    dataset = np.load(DATA_FILE)
    
    # We use panel 'a' (m=2, chi=30, k=20) for the deep dive
    t = dataset['a_time']
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    
    # Top Panel (k=20)
    ax1.plot(t, dataset['a_gpe_rho_k'], color='#5C4A72', linewidth=2.5, alpha=0.9, label=r'GPE ($\rho_{20}$)', rasterized=True)
    ax1.plot(t, dataset['a_ode_rho_k'], color='#F4A582', linewidth=2.0, linestyle='--', label='5-Mode Approx.', rasterized=True)
    ax1.set_ylabel(r"Population $\rho_{20}(t)$", fontsize=14)
    ax1.set_title(rf"Primary Mode Evolution ($k=20$)", fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # Bottom Panel (2k=40)
    ax2.plot(t, dataset['a_gpe_rho_2k'], color='#5C4A72', linewidth=2.5, alpha=0.9, label=r'GPE ($\rho_{40}$)', rasterized=True)
    ax2.plot(t, dataset['a_ode_rho_2k'], color='#F4A582', linewidth=2.0, linestyle='--', label='5-Mode Approx.', rasterized=True)
    ax2.set_ylabel(r"Population $\rho_{40}(t)$", fontsize=14)
    ax2.set_xlabel(r"Time $t$", fontsize=14)
    ax2.set_title(rf"Secondary Harmonic Mode Evolution ($2k=40$)", fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.suptitle(r"GPE vs. 5-Mode Truncation ($\omega_D = 2.03, \chi = 30^\circ$)", fontsize=18, fontweight='bold')
    plt.savefig("five_mode_detailed_HighRes.pdf", dpi=600)
    plt.savefig("five_mode_detailed_HighRes.png", dpi=600, facecolor='white')
    plt.close()
    print("Saved: five_mode_detailed_HighRes.pdf/png")

if __name__ == "__main__":
    generate_and_save_data()
    plot_figure_7_temporal()
    plot_figure_8_phase_space()
    plot_detailed_2panel()
    print("\nAll simulations and plots completed successfully!")