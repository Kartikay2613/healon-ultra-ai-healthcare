import re
import matplotlib.pyplot as plt

# -------- Read file --------
file_path = "training_log.txt"   # your file name

epochs = []
G_total = []
G_GAN = []
G_L1 = []
D_total = []

with open(file_path, "r") as f:
    for line in f:
        # Extract values using regex
        epoch = int(re.search(r"Epoch (\d+)", line).group(1))
        g_total = float(re.search(r"G_total=([\d.]+)", line).group(1))
        g_gan = float(re.search(r"G_GAN=([\d.]+)", line).group(1))
        g_l1 = float(re.search(r"G_L1=([\d.]+)", line).group(1))
        d_total = float(re.search(r"D_total=([\d.]+)", line).group(1))

        epochs.append(epoch)
        G_total.append(g_total)
        G_GAN.append(g_gan)
        G_L1.append(g_l1)
        D_total.append(d_total)

# -------- Plot 1: Generator Loss --------
plt.figure()
plt.plot(epochs, G_total)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Generator Total Loss")
plt.grid()
plt.show()

# -------- Plot 2: Discriminator Loss --------
plt.figure()
plt.plot(epochs, D_total)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Discriminator Loss")
plt.grid()
plt.show()

# -------- Plot 3: GAN vs L1 --------
plt.figure()
plt.plot(epochs, G_GAN, label="GAN Loss")
plt.plot(epochs, G_L1, label="L1 Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GAN vs L1 Loss")
plt.legend()
plt.grid()
plt.show()