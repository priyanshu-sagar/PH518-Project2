import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ---------------------------------------------------------
# SIMULATION PARAMETERS (Matches Chapter 4 definitions)
# ---------------------------------------------------------
N_GRID = 1024
THETA = np.linspace(0, 2*np.pi, N_GRID, endpoint=False)

# Wave numbers corresponding to the spatial FFT grid
K_VEC = np.fft.fftfreq(N_GRID) * N_GRID
K_SHIFTED = np.fft.fftshift(K_VEC)

# Using lambda = 2*pi/2000 to match the Floquet resonance frequency 
# w_D = 4.05 evaluated for mode k=20 from Chapter 3.
LAMBDA = 2 * np.pi / 2000  

# Integration time step. TSSP is unconditionally stable, so dt=5e-4 
# provides excellent phase accuracy while running fast.
DT = 5e-4 

# Pre-calculate the exact kinetic propagator in momentum space
EXP_K = np.exp(-1j * LAMBDA * (K_VEC**2) * DT)

def g_mod(t, alpha, chi_rad, wD, m):
    """Bichromatic temporal modulation of the scattering length."""
    return 1.0 + alpha * (np.cos(chi_rad) * np.cos(wD * t) + np.sin(chi_rad) * np.cos(m * wD * t))

def simulate_gpe(alpha, chi_deg, wD, m, t_final=300):
    """
    Simulates the 1D Gross-Pitaevskii Equation using the Time-Splitting Spectral Method (TSSP).
    Returns the spatiotemporal density history, the momentum spectrum, and the targeted k=20 amplitude.
    """
    chi_rad = np.radians(chi_deg)
    steps = int(t_final / DT)
    
    # Save parameters to keep array sizes manageable
    save_dt = 1.0
    save_interval = int(save_dt / DT)
    
    history_density = []
    history_k20 = []
    time_array = []
    
    # Precompute the entire temporal modulation arrays to avoid Python loop overhead
    t_arr = np.arange(steps) * DT
    t_mid1 = t_arr + DT / 4.0
    t_mid2 = t_arr + 3.0 * DT / 4.0
    
    g_mid1 = 1.0 + alpha * (np.cos(chi_rad) * np.cos(wD * t_mid1) + np.sin(chi_rad) * np.cos(m * wD * t_mid1))
    g_mid2 = 1.0 + alpha * (np.cos(chi_rad) * np.cos(wD * t_mid2) + np.sin(chi_rad) * np.cos(m * wD * t_mid2))
    
    # Pre-multiply constants for the nonlinear phase shift: -1j * pi * DT * g(t)
    phase_mult1 = -1j * np.pi * DT * g_mid1
    phase_mult2 = -1j * np.pi * DT * g_mid2
    
    # Seed the uniform ground state with minuscule white noise + targeted k=20 seed
    np.random.seed(42)
    noise = 1e-4 * (np.random.randn(N_GRID) + 1j * np.random.randn(N_GRID))
    seed_20 = 1e-4 * np.cos(20 * THETA) 
    
    psi = (1.0 + noise + seed_20) / np.sqrt(2 * np.pi)
    
    # Ensure exact density normalization: Integral |psi|^2 d(theta) = 1
    psi /= np.sqrt(np.sum(np.abs(psi)**2) * (2 * np.pi / N_GRID))
    
    for step in tqdm(range(steps), desc=f"GPE Evolution (m={m}, χ={chi_deg}°)"):
        # Save state
        if step % save_interval == 0:
            history_density.append(np.abs(psi)**2)
            time_array.append(t_arr[step])
            # Track the k=20 mode amplitude for the growth curve
            fft_current = np.fft.fft(psi) / N_GRID
            # Extract the specific k=20 component
            idx_20 = np.where(K_VEC == 20)[0][0]
            history_k20.append(np.abs(fft_current[idx_20]))
            
        # TSSP Step 1: Half-step nonlinear potential in real space
        density = psi.real**2 + psi.imag**2
        psi *= np.exp(phase_mult1[step] * density)
        
        # TSSP Step 2: Full-step exact kinetic evolution in momentum space
        psi_k = np.fft.fft(psi)
        psi_k *= EXP_K
        psi = np.fft.ifft(psi_k)
        
        # TSSP Step 3: Final half-step nonlinear potential in real space
        density = psi.real**2 + psi.imag**2
        psi *= np.exp(phase_mult2[step] * density)
        
    final_spectrum = np.abs(np.fft.fftshift(np.fft.fft(psi) / N_GRID))**2
    return np.array(time_array), np.array(history_density), final_spectrum, np.array(history_k20)

def generate_monochromatic_baseline():
    print("\n--- Generating: Monochromatic Baseline ---")
    t_arr, dens_hist, spectrum, _ = simulate_gpe(alpha=0.09, chi_deg=0, wD=4.05, m=1, t_final=300)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [1.5, 1]})
    
    # Left: Spatiotemporal Colormap
    im = ax1.imshow(dens_hist, aspect='auto', extent=[0, 2*np.pi, t_arr[-1], 0], cmap='turbo', vmin=0.1, vmax=0.22)
    ax1.set_title(r"Spatiotemporal Density $|\psi(\theta, t)|^2$", fontsize=15, fontweight='bold')
    ax1.set_xlabel(r"Azimuthal Angle $\theta$", fontsize=13)
    ax1.set_ylabel(r"Time $t$", fontsize=13)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    
    # Right: Final Momentum Spectrum
    ax2.set_yscale('log')
    ax2.fill_between(K_SHIFTED, 1e-10, spectrum, color='navy', alpha=0.7)
    ax2.plot(K_SHIFTED, spectrum, color='black', linewidth=1.0)
    ax2.set_xlim(-40, 40)
    ax2.set_ylim(1e-10, 1.0)
    ax2.set_title(r"Momentum Spectrum $|\hat{\psi}_k|^2$ at $t_{final}$", fontsize=15, fontweight='bold')
    ax2.set_xlabel(r"Wave number $k$", fontsize=13)
    ax2.set_ylabel(r"Population", fontsize=13)
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.suptitle(r"Baseline GPE Dynamics: Monochromatic Drive ($\omega_D = 4.05, \alpha = 0.09$)", fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig("gpe_monochromatic_baseline.png", dpi=300, facecolor='white')
    plt.close()

def generate_bichromatic_m2():
    print("\n--- Generating: Bichromatic Mode Control (1:2) ---")
    angles = [0, 45, 90]
    t_end = 800  # Longer simulation to allow secondary tongues to fully saturate
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    
    for i, chi in enumerate(angles):
        t_arr, dens_hist, spectrum, _ = simulate_gpe(alpha=0.09, chi_deg=chi, wD=2.03, m=2, t_final=t_end)
        
        # Real-space density
        ax_dens = axes[0, i]
        im = ax_dens.imshow(dens_hist, aspect='auto', extent=[0, 2*np.pi, t_arr[-1], 0], cmap='turbo', vmin=0.1, vmax=0.22)
        ax_dens.set_title(rf"Density ($\chi = {chi}^\circ$)", fontsize=16, fontweight='bold')
        ax_dens.set_xlabel(r"Azimuthal Angle $\theta$", fontsize=13)
        if i == 0:
            ax_dens.set_ylabel(r"Time $t$", fontsize=13)
            
        # Momentum Space
        ax_fft = axes[1, i]
        ax_fft.set_yscale('log')
        ax_fft.fill_between(K_SHIFTED, 1e-10, spectrum, color='navy', alpha=0.7)
        ax_fft.plot(K_SHIFTED, spectrum, color='black', linewidth=1.0)
        ax_fft.set_xlim(-40, 40)
        ax_fft.set_ylim(1e-10, 1.0)
        ax_fft.set_title(rf"FFT Spectrum ($\chi = {chi}^\circ$)", fontsize=16, fontweight='bold')
        ax_fft.set_xlabel(r"Wave number $k$", fontsize=13)
        if i == 0:
            ax_fft.set_ylabel(r"Population $|\hat{\psi}_k|^2$", fontsize=13)
        ax_fft.grid(True, linestyle='--', alpha=0.6)

    plt.suptitle(r"Nonlinear GPE Mode Mixing (Ratio 1:2, $\omega_D = 2.03$)", fontsize=22, fontweight='bold')
    plt.savefig("gpe_bichromatic_m2.png", dpi=300, facecolor='white')
    plt.close()

def generate_bichromatic_m3():
    print("\n--- Generating: Bichromatic Mode Control (1:3) ---")
    angles = [0, 45, 90]
    t_end = 1200 # Tertiary tongues require significantly extended onset times
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    
    for i, chi in enumerate(angles):
        t_arr, dens_hist, spectrum, _ = simulate_gpe(alpha=0.09, chi_deg=chi, wD=1.34, m=3, t_final=t_end)
        
        # Real-space density
        ax_dens = axes[0, i]
        im = ax_dens.imshow(dens_hist, aspect='auto', extent=[0, 2*np.pi, t_arr[-1], 0], cmap='turbo', vmin=0.1, vmax=0.22)
        ax_dens.set_title(rf"Density ($\chi = {chi}^\circ$)", fontsize=16, fontweight='bold')
        ax_dens.set_xlabel(r"Azimuthal Angle $\theta$", fontsize=13)
        if i == 0:
            ax_dens.set_ylabel(r"Time $t$", fontsize=13)
            
        # Momentum Space
        ax_fft = axes[1, i]
        ax_fft.set_yscale('log')
        ax_fft.fill_between(K_SHIFTED, 1e-10, spectrum, color='navy', alpha=0.7)
        ax_fft.plot(K_SHIFTED, spectrum, color='black', linewidth=1.0)
        ax_fft.set_xlim(-40, 40)
        ax_fft.set_ylim(1e-10, 1.0)
        ax_fft.set_title(rf"FFT Spectrum ($\chi = {chi}^\circ$)", fontsize=16, fontweight='bold')
        ax_fft.set_xlabel(r"Wave number $k$", fontsize=13)
        if i == 0:
            ax_fft.set_ylabel(r"Population $|\hat{\psi}_k|^2$", fontsize=13)
        ax_fft.grid(True, linestyle='--', alpha=0.6)

    plt.suptitle(r"Nonlinear GPE Mode Mixing (Ratio 1:3, $\omega_D = 1.34$)", fontsize=22, fontweight='bold')
    plt.savefig("gpe_bichromatic_m3.png", dpi=300, facecolor='white')
    plt.close()

def generate_floquet_vs_gpe_comparison():
    print("\n--- Generating: GPE Saturation vs Linear Floquet Theory ---")
    # Simulate slightly past the saturation point
    t_arr, _, _, k20_amp = simulate_gpe(alpha=0.09, chi_deg=0, wD=4.05, m=1, t_final=200)
    
    # Identify the exponential growth regime dynamically to extract Floquet rate
    # We select the region where the amplitude is between 2e-4 and 5e-2
    growth_mask = (k20_amp > 2e-4) & (k20_amp < 5e-2)
    t_growth = t_arr[growth_mask]
    amp_growth = k20_amp[growth_mask]
    
    # Linear fit in log-space: ln(Amp) = sigma * t + ln(A0)
    poly_coeffs = np.polyfit(t_growth, np.log(amp_growth), 1)
    sigma_numerical = poly_coeffs[0]
    A0_numerical = np.exp(poly_coeffs[1])
    
    # Construct the pure theoretical curve extrapolated across the whole time domain
    theoretical_curve = A0_numerical * np.exp(sigma_numerical * t_arr)
    
    plt.figure(figsize=(10, 6))
    
    plt.semilogy(t_arr, k20_amp, color='royalblue', linewidth=3.5, label='GPE / Nonlinear Dynamics')
    plt.semilogy(t_arr, theoretical_curve, color='crimson', linestyle='--', linewidth=2.5, 
                 label=rf'Linear Floquet Theory ($\sigma \approx {sigma_numerical:.4f}$)')
    
    plt.title("Onset and Saturation of the $k=20$ Faraday Mode", fontsize=16, fontweight='bold')
    plt.xlabel("Simulation Time $t$", fontsize=14)
    plt.ylabel(r"Fourier Amplitude $|\hat{\psi}_{k=20}|$", fontsize=14)
    
    # Add annotations and styling perfectly matching the LaTeX report aesthetics
    plt.axvspan(t_growth[0], t_growth[-1], color='gray', alpha=0.1, label='Exponential Growth Phase')
    
    # Point out the saturation
    plt.annotate('Nonlinear Evolution', xy=(175, k20_amp[-1]), xytext=(120, 1e-1),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8),
             fontsize=12, fontweight='bold', ha='center')

    plt.ylim(1e-4, 1.0)
    plt.xlim(0, 200)
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(loc='lower right', fontsize=12)
    
    plt.tight_layout()
    plt.savefig("gpe_vs_floquet_growth.png", dpi=300, facecolor='white')
    plt.close()
    
if __name__ == "__main__":
    print("Initiating Gross-Pitaevskii Equation (GPE) simulations...")
    
    generate_monochromatic_baseline()
    generate_bichromatic_m2()
    generate_bichromatic_m3()
    generate_floquet_vs_gpe_comparison()
    
    print("\nAnalysis sucessfully completed and GPE figure generation successfully completed!")