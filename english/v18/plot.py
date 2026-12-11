import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from scipy.signal import peak_widths
from scipy.optimize import curve_fit
from scipy.ndimage import gaussian_filter1d

###############################################################
########################Background#############################
###############################################################

#Messdaten importieren und von Programmartefakten befreien

Kanal_Background = np.genfromtxt("content/Data/Background.Spe",
                        skip_header = 12,
                        max_rows=8192,
                        dtype=int)

Messzeit = 145697


fig, ax = plt.subplots(1, 1, layout="constrained")
y = np.arange(len(Kanal_Background))
ax.set_xlabel(r"Channel number")
ax.set_ylabel(r"Count")

ax.plot(y, Kanal_Background, "k.", markersize=2)

fig.savefig("build/Background.pdf")

Kanal_Background_norm = Kanal_Background/145697


###############################################################
########################Eu-Quelle##############################
###############################################################

#Messdaten importieren und von Programmartefakten befreien

Kanal = np.genfromtxt("content/Data/Eu.Spe",
                        skip_header = 12,
                        max_rows=8192,
                        dtype=int)

fig, ax = plt.subplots(1, 1, layout="constrained")

Messzeit = 3613
Kanal = Kanal - Kanal_Background_norm * Messzeit
Kanal_rate = Kanal/Messzeit


y = np.arange(len(Kanal))

peaks, properties = find_peaks(
    Kanal,
    prominence=30,
    distance=30
)




print(peaks)


#Energien matchen

Kanal_match = np.array([1027, 2059, 2888, 3447, 3724, 6530])

Energien = np.array([
    121.78,
    244.70,
    344.28,
    411.12,
    443.96,
    778.90
])

params, covariance = np.polyfit(
    Kanal_match,
    Energien,
    1,
    cov=True
)

a = params[0]
b = params[1]

a_error = np.sqrt(covariance[0, 0])
b_error = np.sqrt(covariance[1, 1])

print(f"a = {a:.6f} ± {a_error:.6f} keV/Kanal")
print(f"b = {b:.4f} ± {b_error:.4f} keV")

peak_energies = a * peaks + b

peak_energy_errors = np.sqrt(
    peaks**2 * covariance[0, 0]
    + covariance[1, 1]
    + 2 * peaks * covariance[0, 1]
)


for i in range(len(peaks)):
    print(
        f"Energie: {peak_energies[i]:.2f} "
        f"± {peak_energy_errors[i]:.2f} keV"
    )


print(f"Steigung: {a} keV/Kanal")
print(f"Offset: {b} keV")
print(peak_energies)

Kanal_prozent = Kanal / np.sum(Kanal) * 100

#Plotten mit Kanalnummern

ax.set_xlabel(r"Channel number")
ax.set_ylabel(r"Counts per second")



ax.plot(y, Kanal, "k.", markersize=2)
ax.plot(peaks, Kanal[peaks], "rx", markersize=6,
        label="Detected peaks")
        
ax.legend()       


fig.savefig("build/Eu_spektrum_plot_num.pdf")


#Plotten mit Energien

fig, bx = plt.subplots(1, 1, layout="constrained")

bx.set_xlabel(r"Energy in keV")
bx.set_ylabel(r"Count per second")

Energien_fit = a * y + b

bx.plot(Energien_fit, Kanal, "k.", markersize=2)
bx.plot(a * Kanal_match +b, Kanal[Kanal_match], "rx", markersize=6,
        label="Calibration peaks")
        
bx.legend()       


fig.savefig("build/Eu_spektrum_plot_Energien.pdf")


#Plotten des Fits

x_fit = np.linspace(min(Kanal_match), max(Kanal_match), 8192)
y_fit = a * x_fit + b

fig, cx = plt.subplots(1, 1, layout="constrained")
cx.plot(x_fit, y_fit, "k-", label="Linear fit")
cx.plot(Kanal_match, Energien, "rx", markersize=8)

cx.set_xlabel("Channel number")
cx.set_ylabel("Energy (keV)")

cx.legend()


fig.savefig("build/Eu_spektrum_fit.pdf")


#Plotten pro Sekunde

fig, ax = plt.subplots(1, 1, layout="constrained")

ax.plot(y, Kanal_rate, "k.", markersize=2)


ax.set_xlabel("Channel number")
ax.set_ylabel("Counts per second")
ax.legend()

fig.savefig("build/Eu_spektrum_plot_rate.pdf")


#Peakbreite Bestimmung

def gaussian(x, A, mu, sigma):
    return A * np.exp(-0.5 * ((x - mu) / sigma)**2)

widths, heights, left_ips, right_ips = peak_widths(
    Kanal, peaks, rel_height=0.5
)

fit_Ergebnisse = []

for i, peak in enumerate(peaks):

    # Fitbereich festlegen
    half_window = int(2 * widths[i])

    left = max(0, peak - half_window)
    right = min(len(Kanal) - 1, peak + half_window)

    # Benachbarte Peaks berücksichtigen
    if i > 0:
        left = max(left, (peaks[i-1] + peak) // 2)

    if i < len(peaks) - 1:
        right = min(right, (peak + peaks[i+1]) // 2)

    x_data = np.arange(left, right + 1)
    y_data = Kanal[left:right+1]

    # Startwerte
    p0 = [
        Kanal[peak],
        peak,
        max(widths[i] / 2.355, 0.5)
    ]

    # Gauß-Fit
    popt, pcov = curve_fit(
        gaussian,
        x_data,
        y_data,
        p0=p0,
        bounds=(
            [0, left, 0.1],
            [np.inf, right, np.inf]
        ),
        maxfev=10000
    )

    A, mu, sigma = popt

    # Peakfläche
    area = A * sigma * np.sqrt(2 * np.pi)

    # Unsicherheit der Peakfläche
    var_area = 2 * np.pi * (
        sigma**2 * pcov[0, 0]
        + A**2 * pcov[2, 2]
        + 2 * A * sigma * pcov[0, 2]
    )

    area_error = np.sqrt(max(var_area, 0))

    # Energiekalibrierung
    energy = a * mu + b

    energy_error = np.sqrt(
    mu**2 * covariance[0, 0]
    + covariance[1, 1]
    + 2 * mu * covariance[0, 1]
    + a**2 * pcov[1, 1]
    )


    fit_Ergebnisse.append({
        "channel": mu,
        "energy": energy,
        "sigma": sigma,
        "FWHM": 2.355 * sigma,
        "area": area,
        "area_error": area_error,
        "A": A,
        "left": left,
        "right": right
    })


# Ergebnisse ausgeben
print("\nErgebnisse der Gauß-Fits:")
print("-" * 75)

for r in fit_Ergebnisse:
    print(
        f"Kanal: {r['channel']:8.2f} | "
        f"Energie: {r['energy']:8.2f} keV | "
        f"FWHM: {r['FWHM']:6.2f} | "
        f"Fläche: {r['area']:10.1f} ± "
        f"{r['area_error']:.1f} Counts"
    )


# Spektrum mit Gauß-Fits darstellen
fig, ax = plt.subplots(1, 1, layout="constrained")

ax.plot(y, Kanal, "k.", markersize=2, label="Spectrum")

for r in fit_Ergebnisse:

    x_fit = np.linspace(r["left"], r["right"], 500)

    y_fit = gaussian(
        x_fit,
        r["A"],
        r["channel"],
        r["sigma"]
    )

    ax.plot(x_fit, y_fit, "r-", linewidth=1)

ax.set_xlabel("Channel number")
ax.set_ylabel("Count")
ax.legend()

fig.savefig("build/Eu_spektrum_gaussian_fits.pdf")

print("Breiten")
print(widths)



# Peak auswählen (0 = erster Peak, 1 = zweiter Peak usw.)
i = 6

r = fit_Ergebnisse[i]
print("Fitparameter:")
print(r)
# Messdaten des ausgewählten Peaks
left = r["left"]
right = r["right"]

x_data = np.arange(left, right + 1)
y_data = Kanal[left:right + 1]

# Gauß-Fit berechnen
x_fit = np.linspace(left, right, 500)

y_fit = gaussian(
    x_fit,
    r["A"],
    r["channel"],
    r["sigma"]
)

# Plot erstellen
fig, ax = plt.subplots(1, 1, layout="constrained")

ax.plot(x_data, y_data, "k.", markersize=4,
        label="Measured data")

ax.plot(x_fit, y_fit, "r-",
        label="Gaussian fit")

ax.set_xlabel("Channel number")
ax.set_ylabel("Count")


ax.legend()

fig.savefig("build/Eu_single_peak.pdf")



#Bestimmen der Detektionseffiziens

Eu_Energien = np.array([
    121.78,
    244.70,
    344.28,
    411.12,
    443.96,
    778.90

])

Eu_Intensitaeten = np.array([
    0.2853,
    0.0755,
    0.2659,
    0.02237,
    0.02830,
    0.1296
])


Aktivität = 1082
Aktivität_error = 16

#d = 7.3 + 1.5  
#d = 7.3 -4.7 + 1.5  
#d = 4.7 + 1.5  
d = 4.3 + 1.5  
r = 2.25        

Omega = 2 * np.pi * (1 - d / np.sqrt(d**2 + r**2))

Omega_rel = Omega / (4 * np.pi)

print(f"Raumwinkel: {Omega:.5f}")
print(f"Relativer Raumwinkel: {Omega_rel:.6f}")

Effizienzen = []
Effizienz_errors = []
Energien_eff = []

benutzte_peaks = []

for E_gamma, I_gamma in zip(Eu_Energien, Eu_Intensitaeten):

    # Linien unter 150 keV ausschließen
    if E_gamma < 150:
        continue

    # Nächstgelegenen Gauß-Fit suchen
    abstaende = [
        abs(r["energy"] - E_gamma)
        if i not in benutzte_peaks else np.inf
        for i, r in enumerate(fit_Ergebnisse)
    ]

    peak_index = np.argmin(abstaende)

    # Peakzuordnung kontrollieren
    if abstaende[peak_index] > 10:
        print(f"Kein passender Peak für {E_gamma} keV")
        continue

    benutzte_peaks.append(peak_index)

    r = fit_Ergebnisse[peak_index]

    # Peakfläche und Unsicherheit
    N = r["area"]
    N_error = r["area_error"]

    # Detektionseffizienz
    epsilon = N / (
        Aktivität  * Messzeit * I_gamma * Omega_rel
    )

    # Unsicherheit der Effizienz
    epsilon_error = epsilon * np.sqrt(
        (N_error / N)**2
        + (Aktivität_error / Aktivität)**2
    )

    Energien_eff.append(E_gamma)
    Effizienzen.append(epsilon)
    Effizienz_errors.append(epsilon_error)

    print(
        f"E = {E_gamma:8.2f} keV | "
        f"Peakfläche = {N:10.1f} ± {N_error:.1f} | "
        f"Effizienz = {epsilon:.5f} ± {epsilon_error:.5f}"
    )

Energien_eff = np.array(Energien_eff)
Effizienzen = np.array(Effizienzen)
Effizienz_errors = np.array(Effizienz_errors)


def potenzfunktion(E, c, n):
    return c * E**n


params_eff, covariance_eff = curve_fit(
    potenzfunktion,
    Energien_eff,
    Effizienzen,
    p0=[1, -1],
    sigma=Effizienz_errors,
    absolute_sigma=True,
    maxfev=10000
)

c, n = params_eff

c_error = np.sqrt(covariance_eff[0, 0])
n_error = np.sqrt(covariance_eff[1, 1])

print("\nPotenzfit:")
print(f"c = {c:.6e} ± {c_error:.6e}")
print(f"n = {n:.4f} ± {n_error:.4f}")

# Fitkurve
E_fit = np.linspace(
    min(Energien_eff),
    max(Energien_eff),
    500
)

eff_fit = potenzfunktion(E_fit, c, n)

# Plot
fig, ax = plt.subplots(1, 1, layout="constrained")

ax.errorbar(
    Energien_eff,
    Effizienzen,
    yerr=Effizienz_errors,
    fmt="ko",
    capsize=3,
    label="Measured efficiencies"
)

ax.plot(
    E_fit,
    eff_fit,
    "r-",
    label="Power fit"
)

ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Full-energy peak efficiency")
ax.legend()

fig.savefig("build/Eu_efficiency.pdf")



def kanal_zu_energie(Kanalnummer):
    return a * Kanalnummer + b


def energiefehler(Kanalnummer):
    return np.sqrt(
        Kanalnummer**2 * covariance[0, 0]
        + covariance[1, 1]
        + 2 * Kanalnummer * covariance[0, 1]
    )


def detektionseffizienz(E):
    return c * E**n


def detektionseffizienz_fehler(E):
    jac = np.array([
        E**n,
        c * E**n * np.log(E)
    ])

    return np.sqrt(jac @ covariance_eff @ jac.T)




print("\nENDE KALIBRATION\n")


###############################################################
########################Cs-Quelle##############################
###############################################################

#Messdaten importieren und von Programmartefakten befreien

Kanal = np.genfromtxt("content/Data/Cs.Spe",
                        skip_header = 12,
                        max_rows=8192,
                        dtype=int)

fig, ax = plt.subplots(1, 1, layout="constrained")

Messzeit = 4295
Kanal = Kanal - Kanal_Background_norm * Messzeit
Kanal_rate = Kanal/Messzeit



peak, properties = find_peaks(
    Kanal,
    prominence=500,
    distance=30
    )
    
# Breite bei halber Peakhöhe
width_50 = peak_widths(Kanal, peak, rel_height=0.5)

# Breite bei 10% der Peakhöhe
width_10 = peak_widths(Kanal, peak, rel_height=0.9)

print(peak)
peak_Energie = a * peak + b
print(f"{peak_Energie[0]}keV")

breite_halb_keV = width_50[0] * abs(a)
breite_zehntel_keV = width_10[0] * abs(a)

for i in range(len(peak)):
    print(f"\nPeak bei {peak_Energie[i]:.2f} keV")


y = np.arange(len(Kanal))

Energien = a * y + b

ax.set_xlabel(r"Energy in keV")
ax.set_ylabel(r"Count")


ax.plot([], [], "r-", label="FWHM (50 %)")
ax.plot([], [], "b-", label="Breite (10 %)")
ax.legend()

ax.plot(Energien, Kanal, "k.", markersize=2)

fig.savefig("build/Cs_spektrum_plot.pdf")


# Zusatzplot nur Peak

# Peakbereich festlegen (50 Kanäle zusätzlich links und rechts)
x_left = int(width_10[2][0] - 50)
x_right = int(width_10[3][0] + 50)

# Neue Abbildung
fig_peak, ax_peak = plt.subplots(
    1, 1,
    figsize=(8, 5),
    layout="constrained"
)

# Spektrum darstellen
ax_peak.plot(
    Energien[x_left:x_right],
    Kanal[x_left:x_right],
    "k.",
    markersize=4,
    label="Spektrum"
)

# FWHM (50 %)
ax_peak.hlines(
    width_50[1][0],
    a * width_50[2][0] + b,
    a * width_50[3][0] + b,
    colors="red",
    linewidth=4,
    label="FWHM (50 %)"
)

ax_peak.vlines(
    [a * width_50[2][0] + b, a * width_50[3][0] + b],
    width_50[1][0] - 100,
    width_50[1][0] + 100,
    colors="red",
    linewidth=2.5
)

# 10 %-Breite
ax_peak.hlines(
    width_10[1][0],
    a * width_10[2][0] + b,
    a * width_10[3][0] + b,
    colors="blue",
    linewidth=4,
    label="Breite (10 %)"
)

ax_peak.vlines(
    [a * width_10[2][0] + b, a * width_10[3][0] + b],
    width_10[1][0] - 100,
    width_10[1][0] + 100,
    colors="blue",
    linewidth=2.5
)


# Gaußfunktion (Energie in keV)
def gauss(E, A, mu, sigma, c):
    return A * np.exp(-(E - mu)**2 / (2 * sigma**2)) + c


# Peakbereich für den Fit in keV
fit_left = peak_Energie[0] - 5
fit_right = peak_Energie[0] + 5

# Daten für den Fit
x = Energien[(Energien >= fit_left) & (Energien <= fit_right)]
y = Kanal[(Energien >= fit_left) & (Energien <= fit_right)]

# Startparameter
p0 = [
    max(y) - min(y),  # Amplitude
    peak_Energie[0],  # Peakposition
    1.0,              # Sigma
    min(y)            # Untergrund
]

# Gauß-Fit
popt, pcov = curve_fit(
    gauss,
    x,
    y,
    p0=p0,
    maxfev=10000
)


A_fit, mu_fit, sigma_fit, c_fit = popt


perr = np.sqrt(np.diag(pcov))

A_err, mu_err, sigma_err, c_err = perr



FWHM_fit = 2 * np.sqrt(2 * np.log(2)) * abs(sigma_fit)
FWHM_err = 2 * np.sqrt(2 * np.log(2)) * sigma_err


width_10_fit = 2 * np.sqrt(2 * np.log(10)) * abs(sigma_fit)
width_10_err = 2 * np.sqrt(2 * np.log(10)) * sigma_err

print(f"FWHM Fit: ({FWHM_fit:.3f} ± {FWHM_err:.3f}) keV")
print(f"10%-Breite Fit: ({width_10_fit:.3f} ± {width_10_err:.3f}) keV")


print(f"FWHM Fit: ({FWHM_fit:.3f} ± {FWHM_err:.3f}) keV")

print("\nFitparameter des Gaußfits:")
print(f"Amplitude A:       ({A_fit:.2f} ± {A_err:.2f}) Counts")
print(f"Peakposition μ:    ({mu_fit:.3f} ± {mu_err:.3f}) keV")
print(f"Standardabw. σ:    ({sigma_fit:.3f} ± {sigma_err:.3f}) keV")
print(f"Untergrund c:      ({c_fit:.2f} ± {c_err:.2f}) Counts")


#Gauß-Fit
E_fit = np.linspace(fit_left, fit_right, 1000)
K_fit = gauss(E_fit, *popt)

ax_peak.plot(
    E_fit,
    K_fit,
    color="green",
    linewidth=2,
    label="Gaussian fit"
)

ax_peak.set_xlabel("Energy in keV")
ax_peak.set_ylabel("Count")
ax_peak.set_title(f"Cs-Peak at {peak_Energie[0]:.2f} keV")

ax_peak.legend()


fig_peak.savefig("build/Cs_peak_detail.pdf")

plt.close(fig_peak)


#Compton Kante finden
print("\nCompton\n")

mec2 = 511       
E_gamma = 661.3
epsilon = E_gamma / mec2


#Theoretische Compton-Kante
E_CE_theorie = E_gamma * (1 - 1 / (1 + 2 * epsilon))

print(f"Theoretische Compton-Kante: {E_CE_theorie:.3f} keV")

def compton_roh(E):

    shape = (
        2
        + (E / (E_gamma - E))**2
        * (
            1 / epsilon**2
            + (E_gamma - E) / E_gamma
            - (2 / epsilon) * ((E_gamma - E) / E)
        )
    )

    return shape


fit_left = 350
fit_right = 530

mask = (
    (Energien >= fit_left)
    & (Energien <= fit_right)
)

x_compton = Energien[mask]
y_compton = Kanal[mask]


fig, ax = plt.subplots(layout="constrained")

ax.plot(
    x_compton,
    y_compton,
    "k.",
    markersize=3
)

ax.axvline(
    E_CE_theorie,
    color="red",
    linestyle="--",
    label="Theoretical Compton edge"
)

ax.set_xlabel("Energy in keV")
ax.set_ylabel("Counts")
ax.legend()

fig.savefig("build/Cs_Compton_range.pdf")



def compton_fit(E, N, E_edge, c):

    spectrum = np.zeros_like(E, dtype=float)

    mask = (E > 0) & (E < E_edge)

    spectrum[mask] = compton_roh(E[mask])

    return N * spectrum + c


p0 = [
    1000,
    E_CE_theorie,
    0
]

popt_compton, pcov_compton = curve_fit(
    compton_fit,
    x_compton,
    y_compton,
    p0=p0,
    bounds=(
        [0, 450, -np.inf],
        [np.inf, 500, np.inf]
    ),
    maxfev=30000
)



N_fit, E_edge_fit, c_fit = popt_compton

errors = np.sqrt(np.diag(pcov_compton))

N_error, E_edge_error, c_error = errors

print("\nCompton-Fit:")
print(f"Normierung:    {N_fit:.3f} ± {N_error:.3f}")
print(f"Compton-Kante: {E_edge_fit:.3f} ± {E_edge_error:.3f} keV")
print(f"Untergrund:    {c_fit:.3f} ± {c_error:.3f}")


E_plot = np.linspace(fit_left, fit_right, 1000)

K_plot = compton_fit(
    E_plot,
    *popt_compton
)


fig_compton, ax_compton = plt.subplots(
    figsize=(8, 5),
    layout="constrained"
)

ax_compton.plot(
    x_compton,
    y_compton,
    "k.",
    markersize=3,
    label="Measured spectrum"
)

ax_compton.plot(
    E_plot,
    K_plot,
    color="green",
    linewidth=2,
    label="Compton fit"
)


ax_compton.axvline(
    E_edge_fit,
    color="red",
    linestyle="--",
    label=f"Experimental edge: {E_edge_fit:.2f} keV"
)

ax_compton.axvline(
    E_CE_theorie,
    color="blue",
    linestyle=":",
    label=f"Theoretical edge: {E_CE_theorie:.2f} keV"
)

ax_compton.set_xlabel("Energy in keV")
ax_compton.set_ylabel("Counts")
ax_compton.set_title("Compton edge of Cs-137")

ax_compton.legend()

fig_compton.savefig("build/Cs_Compton_fit.pdf")

plt.close(fig_compton)


#Backsscttering peak theorie
print("\n")
print(E_gamma)
print(mec2)

def backscattering(E_gamma, mec2):
    E_Back = E_gamma / (1 + (2 * E_gamma / mec2))
    return E_Back


E_Back = backscattering(E_gamma, mec2)

print(f"Backscattering-Energie: {E_Back:.4f} keV")


#Experimentell

mask = (Energien >= 140) & (Energien <= 240)

E_back = Energien[mask]
N_back = Kanal[mask]

plt.figure(figsize=(8, 5))
plt.plot(E_back, N_back, label="Messdaten")

plt.xlabel("Energy [keV]")
plt.ylabel("Counts")
plt.title("Backscattering peak of Cs-137")
plt.grid()
plt.legend()

plt.savefig("build/Cs_backscattering_bereich.pdf")


peaks, properties = find_peaks(
    N_back,
    prominence=10,
    distance=5
)

if len(peaks) == 0:
    raise ValueError("Kein Peak gefunden!")

# Höchsten gefundenen Peak auswählen
peak_index = peaks[np.argmax(N_back[peaks])]

E_peak = E_back[peak_index]
N_peak = N_back[peak_index]

print(f"Gefundener Peak bei: {E_peak:.4f} keV")
print(f"Counts am Peak: {N_peak}")


# Fitbereich um den gefundenen Peak
fit_mask = (
    (E_back >= E_peak - 50) &
    (E_back <= E_peak + 50)
)




x_fit = E_back[fit_mask]
y_fit = N_back[fit_mask]





A0 = N_peak - np.min(y_fit)
mu0 = E_peak
sigma0 = 10
C0 = np.min(y_fit)

p0 = [A0, mu0, sigma0, C0]

#Gaußfit
popt, pcov = curve_fit(
    gauss,
    x_fit,
    y_fit,
    p0=p0,
    maxfev=10000
)

A, mu, sigma, C = popt
errors = np.sqrt(np.diag(pcov))

print("\nGaußfit:")
print(f"Peakposition: {mu:.4f} ± {errors[1]:.4f} keV")
print(f"Sigma:        {sigma:.4f} ± {errors[2]:.4f} keV")
print(f"c: {c:.4f} ± {errors[1]:.4f}")
print(f"FWHM:         {2.355*sigma:.4f} keV")

# Effizienzkorrektur
epsilon_back = detektionseffizienz(E_back)

N_back_korr = N_back / epsilon_back


y_fit_korr = N_back_korr[fit_mask]

p0_korr = [
    max(y_fit_korr) - min(y_fit_korr),
    mu,
    sigma,
    min(y_fit_korr)
]


popt_korr, pcov_korr = curve_fit(
    gauss,
    x_fit,
    y_fit_korr,
    p0=p0_korr,
    maxfev=10000
)

A_korr, mu_korr, sigma_korr, C_korr = popt_korr
errors_korr = np.sqrt(np.diag(pcov_korr))

print("\nEffizienzkorrigierter Peak:")
print(f"Peakposition: {mu_korr:.4f} ± {errors_korr[1]:.4f} keV")
print(f"Sigma: {sigma_korr:.4f} {errors_korr[2]:.4f}keV")
print(f"c: {c:.4f} ± {errors_korr[3]:.4f}")

x_smooth = np.linspace(min(x_fit), max(x_fit), 1000)

plt.figure(figsize=(8, 5))

plt.plot(
    E_back,
    N_back_korr,
    "k.",
    label="Efficiency-corrected spectrum"
)

plt.plot(
    x_smooth,
    gauss(x_smooth, *popt_korr),
    "r-",
    label="Gaussian fit"
)

plt.axvline(
    mu_korr,
    color="green",
    linestyle="--",
    label=f"Peak position: {mu_korr:.2f} keV"
)

plt.xlabel("Energy [keV]")
plt.ylabel("Efficiency-corrected counts")
plt.title("Efficiency-corrected backscattering peak of Cs-137")
plt.grid()
plt.legend()

plt.savefig("build/Cs_backscattering_fit_korr.pdf")
plt.close()

def detektionseffizienz(E):
    return c * E**n

E_Cs = 661.7

P_voll = detektionseffizienz(E_Cs)

print("\nWahrscheinlichkeit der vollständigen Energieabsorption:")
print(f"P_voll = {P_voll:.5f}")
print(f"P_voll = {P_voll*100:.2f} %")

#x_smooth = np.linspace(min(x_fit), max(x_fit), 1000)
#
#plt.figure(figsize=(8, 5))
#plt.plot(E_back, N_back, label="measured spectrum")
#plt.plot(x_smooth, gauss(x_smooth, *popt),
#         'r-', label="Gaussian fit")
#plt.axvline(mu, color='green', linestyle='--',
#            label=f"peak energy: {mu:.2f} keV")
#
#plt.xlabel("Energy [keV]")
#plt.ylabel("Counts")
#plt.title("Backscattering peak of Cs-137")
#plt.grid()
#plt.legend()
#
#plt.savefig("build/Cs_backscattering_fit.pdf")

print("\nENDE Cs\n")

###############################################################
########################Ba-Quelle##############################
###############################################################

#Messdaten importieren und von Programmartefakten befreien

Kanal = np.genfromtxt("content/Data/Ba.Spe",
                        skip_header = 12,
                        max_rows=8192,
                        dtype=int)

fig, ax = plt.subplots(1, 1, layout="constrained")

Messzeit = 4740
Kanal = Kanal - Kanal_Background_norm * Messzeit
Kanal_rate = Kanal/Messzeit

y = np.arange(len(Kanal))
Energien_Ba = a * y + b

mask = Energien_Ba >= 150

Energien_Ba_korr = Energien_Ba[mask]
Kanal_korr = Kanal[mask] / detektionseffizienz(Energien_Ba_korr)
Kanal_rate_korr = Kanal_rate[mask] / detektionseffizienz(Energien_Ba_korr)

ax.plot(Energien_Ba[mask], Kanal_korr, "k.", markersize=2)
ax.set_xlabel(r"Energy in keV")
ax.set_ylabel(r"Count")


fig.savefig("build/Ba_spektrum_plot.pdf")


#peaks
x_min = 500  # z. B. Kanalnummer
x_max = 8192


Kanal_Ausschnitt = Kanal[x_min:x_max]


peaks, properties = find_peaks(
    Kanal_Ausschnitt,
    prominence=50,
    distance=20
)
peaks = peaks + 500

peak_energien = a * peaks + b

print("Gefundene Ba-Peaks:")


for i, peak in enumerate(peaks):
    print(
        f"Kanal: {peak:5d} | "
        f"Energie: {peak_energien[i]:.2f} keV | "
        f"Counts: {Kanal[peak]:.1f}"
    )

fig, ax = plt.subplots(1, 1, layout="constrained")

ax.plot(
    Energien_Ba,
    Kanal,
    "k.",
    markersize=2,
    label="Ba spectrum"
)

ax.plot(
    peak_energien,
    Kanal[peaks],
    "rx",
    markersize=7,
    label="Detected peaks"
)

ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Counts")
ax.legend()

fig.savefig("build/Ba_peaks.pdf")


#fitten
fig, ax = plt.subplots(1, 1, layout="constrained")

ax.plot(
    Energien_Ba,
    Kanal,
    "k.",
    markersize=2,
    label="Measured spectrum"
)

fit_Ergebnisse_Ba = []
widths_Ba, heights_Ba, left_ips_Ba, right_ips_Ba = peak_widths(
    Kanal, peaks, rel_height=0.5
)

for i, peak in enumerate(peaks):

    half_window = int(2 * widths_Ba[i])

    left = max(0, peak - half_window)
    right = min(len(Kanal) - 1, peak + half_window)

    if i > 0:
        left = max(left, (peaks[i-1] + peak) // 2)

    if i < len(peaks) - 1:
        right = min(right, (peak + peaks[i+1]) // 2)

    x_data = np.arange(left, right + 1)
    y_data = Kanal[left:right+1]

    p0 = [
        Kanal[peak],
        peak,
        max(widths_Ba[i] / 2.355, 0.5)
    ]

    popt, pcov = curve_fit(
        gaussian,
        x_data,
        y_data,
        p0=p0,
        bounds=(
            [0, left, 0.1],
            [np.inf, right, np.inf]
        ),
        maxfev=10000
    )

    A, mu, sigma = popt

    area = A * sigma * np.sqrt(2 * np.pi)

    area_error = np.sqrt(max(
        2 * np.pi * (
            sigma**2 * pcov[0, 0]
            + A**2 * pcov[2, 2]
            + 2 * A * sigma * pcov[0, 2]
        ), 0
    ))

    fit_Ergebnisse_Ba.append({
        "channel": mu,
        "energy": a * mu + b,
        "energy_error": np.sqrt(
        mu**2 * covariance[0, 0]
        + covariance[1, 1]
        + 2 * mu * covariance[0, 1]
        + a**2 * pcov[1, 1]
            ),
        "sigma": sigma,
        "FWHM": 2.355 * sigma,
        "area": area,
        "area_error": area_error,
        "A": A,
        "left": left,
        "right": right
    })
    

for r in fit_Ergebnisse_Ba:

    x_fit = np.linspace(r["left"], r["right"], 500)

    y_fit = gaussian(
        x_fit,
        r["A"],
        r["channel"],
        r["sigma"]
    )

    E_fit = a * x_fit + b

    ax.plot(
        E_fit,
        y_fit,
        "r-",
        linewidth=1
    )

ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Counts")
ax.legend()

fig.savefig("build/Ba_gaussian_fits.pdf")

print("\nErgebnisse der Ba-Gauß-Fits:")

for r in fit_Ergebnisse_Ba:
    print(
        f"Kanal: {r['channel']:.2f} | "
        f"Energie: {r['energy']:.2f} keV | "
        f"EnergieFehler: {r['energy_error']:.2f} keV | "
        f"FWHM: {r['FWHM']:.2f} | "
        f"Fläche: {r['area']:.1f} ± "
        f"{r['area_error']:.1f} Counts"
    )
    
    
#Aktivitätsbestimmung
Ba_Energien = np.array([
    81.00,
    160.61,
    276.40,
    302.85,
    356.02,
    383.85
])

Ba_Intensitaeten = np.array([
    0.3406,
    0.0065,
    0.0716,
    0.1833,
    0.6205,
    0.0894
])

Aktivitaeten_Ba = []
Aktivitaeten_Ba_errors = []

print("\nBa-133 Aktivitätsbestimmung")
print("-" * 90)

for E_gamma, W_gamma in zip(Ba_Energien, Ba_Intensitaeten):

    # Effizienzkalibrierung nur oberhalb von 150 keV verwenden
    if E_gamma <= 150:
        print(f"{E_gamma:.2f} keV: Keine zuverlässige "
              "Effizienzkalibrierung vorhanden.")
        continue


    abstaende = np.array([
        abs(r["energy"] - E_gamma)
        for r in fit_Ergebnisse_Ba
    ])

    peak_index = np.argmin(abstaende)

    if abstaende[peak_index] > 5:
        print(f"Kein passender Peak für {E_gamma:.2f} keV")
        continue

    r = fit_Ergebnisse_Ba[peak_index]


    Z = r["area"]
    Z_error = r["area_error"]


    E = r["energy"]
    E_error = r["energy_error"]

    Q = detektionseffizienz(E)

    Q_error = np.sqrt(
        detektionseffizienz_fehler(E)**2
        + (Q * n / E * E_error)**2
    )



    A_Ba = Z / (Q * W_gamma * Messzeit * Omega_rel)

    A_Ba_error = A_Ba * np.sqrt(
        (Z_error / Z)**2
        + (Q_error / Q)**2
    )

    Aktivitaeten_Ba.append(A_Ba)
    Aktivitaeten_Ba_errors.append(A_Ba_error)

    print(
        f"E_gamma = {E_gamma:7.2f} keV | "
        f"Z = {Z:9.1f} ± {Z_error:6.1f} | "
        f"Q = {Q:.5f} ± {Q_error:.5f} | "
        f"A = {A_Ba:.2f} ± {A_Ba_error:.2f} Bq"
    )
    
    
Aktivitaeten_Ba = np.array(Aktivitaeten_Ba)
Aktivitaeten_Ba_errors = np.array(Aktivitaeten_Ba_errors)


gewichte = 1 / Aktivitaeten_Ba_errors**2

A_mittel = np.sum(
    gewichte * Aktivitaeten_Ba
) / np.sum(gewichte)

A_mittel_error = np.sqrt(1 / np.sum(gewichte))


print("\nErgebnis Ba-133:")
print("-" * 50)

print(
    f"Mittlere Aktivität: "
    f"{A_mittel:.2f} ± {A_mittel_error:.2f} Bq"
)



###############################################################
####################Unbekannte-Quelle##########################
###############################################################

Kanal = np.genfromtxt("content/Data/unkown.Spe",
                        skip_header=12,
                        max_rows=8192,
                        dtype=int)

fig, ax = plt.subplots(1, 1, layout="constrained")

Messzeit = 3535
Kanal = Kanal - Kanal_Background_norm * Messzeit
Kanal_rate = Kanal / Messzeit

y = np.arange(len(Kanal))
Energien_unknown = a * y + b


Kanal_korr = Kanal / detektionseffizienz(Energien_unknown)

ax.plot(
    Energien_unknown,
    Kanal_korr,
    "k.",
    markersize=2
)

ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Efficiency-corrected counts")

fig.savefig("build/unkown_spektrum_plot.pdf")



peaks, properties = find_peaks(
    Kanal,
    prominence=65,
    distance=75
)


peak_energien = a * peaks + b

print("Gefundene Peaks der unbekannten Quelle:")
print("-" * 60)

for i, peak in enumerate(peaks):
    print(
        f"Kanal: {peak:5d} | "
        f"Energie: {peak_energien[i]:.2f} keV | "
        f"Counts: {Kanal[peak]:.1f}"
    )

mask_high = (
    (Energien_unknown >= 500)
    & (Energien_unknown <= 900)
)

Kanal_high = Kanal[mask_high]
Energien_high = Energien_unknown[mask_high]

peaks_high, properties_high = find_peaks(
    Kanal_high,
    prominence=30,
    distance=30
)

offset = np.where(mask_high)[0][0]
peaks_high = peaks_high + offset

peak_energien_high = a * peaks_high + b


print("\nZusätzliche Peaks zwischen 500 und 900 keV:")
print("-" * 60)

for i, peak in enumerate(peaks_high):
    print(
        f"Kanal: {peak:5d} | "
        f"Energie: {peak_energien_high[i]:.2f} keV | "
        f"Counts: {Kanal[peak]:.1f}"
    )


peaks_gesamt = np.concatenate((peaks, peaks_high))

peaks_gesamt = np.unique(peaks_gesamt)

peak_energien_gesamt = a * peaks_gesamt + b

peaks_ausschliessen = [59, 8044]  


peaks_plot = peaks_gesamt[
    ~np.isin(peaks_gesamt, peaks_ausschliessen)
]

peak_energien_plot = a * peaks_plot + b


fig, ax = plt.subplots(1, 1, layout="constrained")

ax.plot(
    Energien_unknown,
    Kanal,
    "k.",
    markersize=2,
    label="Unknown spectrum"
)

ax.plot(
    peak_energien_plot,
    Kanal[peaks_plot],
    "rx",
    markersize=7,
    label="Detected peaks"
)

ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Counts")
ax.set_title("Unknown source")
ax.legend()

fig.savefig("build/Unknown_peaks.pdf")



#Aktivität bestimmen

#Gauß-Fits der unbekannten Quelle

fit_Ergebnisse_unknown = []

peaks = peaks_plot

fig, ax = plt.subplots(1, 1, layout="constrained")

ax.plot(
    Energien_unknown,
    Kanal,
    "k.",
    markersize=2,
    label="Measured spectrum"
)

for i, peak in enumerate(peaks):

    half_window = 30

    left = max(0, peak - half_window)
    right = min(len(Kanal) - 1, peak + half_window)

    if i > 0:
        left = max(left, (peaks[i-1] + peak) // 2)

    if i < len(peaks) - 1:
        right = min(right, (peak + peaks[i+1]) // 2)

    x_data = np.arange(left, right + 1)
    y_data = Kanal[left:right+1]

    p0 = [
        max(y_data) - min(y_data),
        peak,
        3
    ]

    popt, pcov = curve_fit(
        gaussian,
        x_data,
        y_data,
        p0=p0,
        bounds=(
            [0, left, 0.1],
            [np.inf, right, np.inf]
        ),
        maxfev=10000
    )

    A, mu, sigma = popt

  
    area = A * sigma * np.sqrt(2 * np.pi)

    area_error = np.sqrt(max(
        2 * np.pi * (
            sigma**2 * pcov[0, 0]
            + A**2 * pcov[2, 2]
            + 2 * A * sigma * pcov[0, 2]
        ), 0
    ))

    energy = a * mu + b

    energy_error = np.sqrt(
        mu**2 * covariance[0, 0]
        + covariance[1, 1]
        + 2 * mu * covariance[0, 1]
        + a**2 * pcov[1, 1]
    )

    fit_Ergebnisse_unknown.append({
        "channel": mu,
        "energy": energy,
        "energy_error": energy_error,
        "sigma": sigma,
        "FWHM": 2.355 * sigma,
        "area": area,
        "area_error": area_error,
        "A": A,
        "left": left,
        "right": right
    })

    x_fit = np.linspace(left, right, 500)

    ax.plot(
        a * x_fit + b,
        gaussian(x_fit, *popt),
        "r-"
    )


ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Counts")
ax.legend()

fig.savefig("build/Unknown_gaussian_fits.pdf")


print("\nGauß-Fits der unbekannten Quelle")
print("-" * 80)

for r in fit_Ergebnisse_unknown:
    print(
        f"Energie: {r['energy']:.2f} ± "
        f"{r['energy_error']:.2f} keV | "
        f"Fläche: {r['area']:.1f} ± "
        f"{r['area_error']:.1f} Counts"
    )


#Aktivität aus Fits berechnen


Isotope_unknown = {

    "Pb-214": [
        (242.00, 0.07268),
        (295.22, 0.18414),
        (351.93, 0.35600)
    ],

    "Bi-214": [
        (609.31, 0.4549),
        (665.45, 0.01520),
        (768.36, 0.04892)
    ],

    "Ra-226": [
        (186.21, 0.0359)
    ],
}

Aktivitaeten_unknown = {}

print("\nAktivitaetsbestimmung unbekannte Quelle")
print("=" * 90)

for isotop, linien in Isotope_unknown.items():

    aktivitaeten = []
    aktivitaeten_errors = []

    print(f"\n{isotop}")
    print("-" * 90)

    for E_gamma, I_gamma in linien:

        abstaende = np.array([
            abs(r["energy"] - E_gamma)
            for r in fit_Ergebnisse_unknown
        ])

        peak_index = np.argmin(abstaende)

        if abstaende[peak_index] > 5:
            print(f"Kein passender Peak bei {E_gamma} keV")
            continue

        r = fit_Ergebnisse_unknown[peak_index]

        N = r["area"]
        N_error = r["area_error"]

        epsilon = detektionseffizienz(E_gamma)

        epsilon_error = detektionseffizienz_fehler(E_gamma)

        A_iso = N / (
            Messzeit
            * I_gamma
            * epsilon
            * Omega_rel
        )

        A_iso_error = A_iso * np.sqrt(
            (N_error / N)**2
            + (epsilon_error / epsilon)**2
        )

        aktivitaeten.append(A_iso)
        aktivitaeten_errors.append(A_iso_error)

        print(
            f"E_gamma = {E_gamma:7.2f} keV | "
            f"N = {N:10.1f} +/- {N_error:7.1f} | "
            f"Effizienz = {epsilon:.5f} | "
            f"A = {A_iso:9.2f} +/- "
            f"{A_iso_error:.2f} Bq"
        )

    if len(aktivitaeten) == 0:
        continue

    aktivitaeten = np.array(aktivitaeten)
    aktivitaeten_errors = np.array(aktivitaeten_errors)

    gewichte = 1 / aktivitaeten_errors**2

    A_mittel = np.sum(
        gewichte * aktivitaeten
    ) / np.sum(gewichte)

    A_mittel_error = np.sqrt(
        1 / np.sum(gewichte)
    )

    Aktivitaeten_unknown[isotop] = (
        A_mittel,
        A_mittel_error
    )

    print("\nGewichtete mittlere Aktivitaet:")
    print(
        f"A({isotop}) = "
        f"{A_mittel:.2f} +/- "
        f"{A_mittel_error:.2f} Bq"
    )

print("\nZusammenfassung")
print("=" * 60)

for isotop, (A, A_error) in Aktivitaeten_unknown.items():

    print(
        f"{isotop}: {A:.2f} +/- {A_error:.2f} Bq"
    )