# ----------------------------------------------------------
# 1. Instalacion de librerias
# ----------------------------------------------------------
# Librerías necesarias
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, cheby1, firwin

# ----------------------------------------------------------
# 2. Generación de la señal
# ----------------------------------------------------------
# Frecuencia de muestreo y duración
fs = 2000           # Frecuencia de muestreo (Hz)
T = 1.0             # Duración de la señal (segundos)
ts = 1 / fs         # Intervalo de muestreo
n = np.arange(0, T, ts)  # Vector de tiempo

# Creación de una señal compuesta (10 Hz, 100 Hz y 500 Hz)
signal = np.sin(2*np.pi*10*n) + np.sin(2*np.pi*100*n) + np.sin(2*np.pi*500*n)

# Agregar ruido blanco
noise = np.random.normal(0, 0.5, len(n))
input_signal = signal + noise

# Graficar señal original
plt.figure(figsize=(10, 4))
plt.plot(n, input_signal, color='steelblue')
plt.title('Señal original con ruido')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.grid(True)
plt.show()

# ----------------------------------------------------------
# 3. Filtro pasa bajos (Butterworth)
# ----------------------------------------------------------
# Permite frecuencias menores a 150 Hz
b, a = butter(4, 150 / (fs / 2), btype='low')
filtered_low = filtfilt(b, a, input_signal)

# ----------------------------------------------------------
# 4. Filtro pasa altos (Chebyshev tipo I)
# ----------------------------------------------------------
# Permite frecuencias mayores a 200 Hz
b, a = cheby1(4, 5, 200 / (fs / 2), btype='high')
filtered_high = filtfilt(b, a, input_signal)

# ----------------------------------------------------------
# 5. Filtro pasa bandas (FIR con ventana Hamming)
# ----------------------------------------------------------
# Permite solo frecuencias entre 80 Hz y 300 Hz
numtaps = 101
lowcut = 80
highcut = 300
b = firwin(numtaps, [lowcut / (fs / 2), highcut / (fs / 2)], pass_zero=False)
filtered_band = filtfilt(b, [1.0], input_signal)

# ----------------------------------------------------------
# 6. Visualización de los resultados
# ----------------------------------------------------------
plt.figure(figsize=(10, 8))

# Señal filtrada pasa bajos
plt.subplot(3, 1, 1)
plt.plot(n, filtered_low, color='green')
plt.title('Filtro Pasa Bajos (Butterworth)')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.grid(True)

# Señal filtrada pasa altos
plt.subplot(3, 1, 2)
plt.plot(n, filtered_high, color='orange')
plt.title('Filtro Pasa Altos (Chebyshev I)')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.grid(True)

# Señal filtrada pasa bandas
plt.subplot(3, 1, 3)
plt.plot(n, filtered_band, color='purple')
plt.title('Filtro Pasa Bandas (FIR con ventana Hamming)')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.grid(True)

plt.tight_layout()
plt.show()

