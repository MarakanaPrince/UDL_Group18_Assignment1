
<div align="center" style="color: navy !important;">

# Representation Learning Using Autoencoders
### Comparative Study of PCA, Single-Layer Autoencoder, and Deep Convolutional Autoencoder

![BITS Pilani Logo](assets/bits_logo.png)

</div>

<div align="center" style="color: navy !important;">
<b>Prince A Marakana</b> <br>
<b>Student ID:</b> 2025AC05430<br>
M.Tech. Artificial Intelligence/Machine Learning
</div>

<div align="justify" style="color: navy !important;">

## 1. Experimental Setup & Methodology
To evaluate unsupervised representation learning across varying levels of spatial complexity, both benchmark datasets were standardized to identical dimensions:

* **MNIST:** 50,000 training and 10,000 test grayscale images ($28 \times 28 \times 1$), normalized to pixel intensities in $[0, 1]$.
* **CIFAR-10 (Grayscale):** 50,000 training and 10,000 test RGB images converted to luminance grayscale (`0.299R + 0.587G + 0.114B`), resized via bilinear interpolation to $28 \times 28 \times 1$, and normalized to $[0, 1]$.

All three models compress each 784-pixel image into a **28-dimensional latent representation** (a $28\times$ compression ratio). Reconstruction quality is measured using average per-image **Peak Signal-to-Noise Ratio (PSNR)** in decibels (dB), and semantic feature quality is evaluated using a downstream **Logistic Regression** classifier (`max_iter=1000`) via both standard train-to-test evaluation and **5-fold cross-validation** on the encoded test set.

### Model Architectures & Hyperparameters

| Model | Architecture / Configuration | Training Settings |
| :--- | :--- | :--- |
| **Task 1: Standard PCA** | Top 28 principal components ($784 \rightarrow 28 \rightarrow 784$) | Exact covariance eigendecomposition |
| **Task 2: Single-Layer AE** | `Dense(28, ReLU)` $\rightarrow$ `Dense(784, Sigmoid)` | Adam optimizer, MSE loss, 30 epochs, batch size 256 |
| **Task 3: Deep ConvAE** | `Conv2D(32, 64, s=2)` $\rightarrow$ `Dense(28)` $\rightarrow$ `Conv2DTranspose(64, 32, s=2)` | Adam optimizer, MSE loss, 30 epochs, batch size 256 |

---

## 2. Quantitative Results
The table below summarizes the average per-image reconstruction PSNR and downstream classification accuracies across both datasets for Tasks 1–3.

| Dataset | Method | Avg Test PSNR (dB) | Standard Test Accuracy | 5-Fold CV Accuracy (Test Set) |
| :--- | :--- | :---: | :---: | :---: |
| **MNIST** | Task 1: Standard PCA | 18.07 dB | 89.41% | 88.53% |
| **MNIST** | Task 2: Single-Layer Autoencoder | 20.10 dB | 89.43% | 88.71% |
| **MNIST** | Task 3: Deep Convolutional Autoencoder | **24.09 dB** | **93.03%** | **92.37%** |
| **CIFAR-10** | Task 1: Standard PCA | **21.48 dB** | **29.74%** | **29.38%** |
| **CIFAR-10** | Task 2: Single-Layer Autoencoder | 19.75 dB | 28.95% | 28.85% |
| **CIFAR-10** | Task 3: Deep Convolutional Autoencoder | 20.99 dB | 29.61% | 29.14% |

---

## 3. Visual Comparison of Reconstructed Test Images

### 3.1 MNIST Test Reconstructions (10 Random Samples)
*(Top row: Original images | Bottom row: Reconstructed images)*

* **Task 1: Standard PCA (PSNR: 18.07 dB)**
  ![Task 1 MNIST](assets/task1_mnist.png)

* **Task 2: Single-Layer Autoencoder (PSNR: 20.10 dB)**
  ![Task 2 MNIST](assets/task2_mnist.png)

* **Task 3: Deep Convolutional Autoencoder (PSNR: 24.09 dB)**
  ![Task 3 MNIST](assets/task3_mnist.png)

---

### 3.2 Grayscale CIFAR-10 Test Reconstructions (10 Random Samples)
*(Top row: Original images | Bottom row: Reconstructed images)*

* **Task 1: Standard PCA (PSNR: 21.48 dB)**
  ![Task 1 CIFAR10](assets/task1_cifar.png)

* **Task 2: Single-Layer Autoencoder (PSNR: 19.75 dB)**
  ![Task 2 CIFAR10](assets/task2_cifar.png)

* **Task 3: Deep Convolutional Autoencoder (PSNR: 20.99 dB)**
  ![Task 3 CIFAR10](assets/task3_cifar.png)

---

## 4. Key Observations & Comparative Analysis

1. **Power of Spatial Inductive Bias on Structured Data (MNIST):**
   On MNIST, reconstruction quality and classification accuracy improve substantially as models move from flat linear projections to spatial hierarchies. Standard PCA (18.07 dB) produces faint background ghosting because it relies on linear combinations of global pixel templates. Introducing non-linear activations (`ReLU` + `Sigmoid`) in the Single-Layer AE suppresses background noise and sharpens digit edges (+2.03 dB jump to 20.10 dB), though linear separability remains virtually unchanged (~88.7% CV accuracy). By preserving the 2D spatial grid via convolutional filters, the Deep ConvAE learns local stroke and curve primitives, yielding a major jump to **24.09 dB PSNR** and **92.37% 5-fold CV accuracy**.

2. **Dataset Complexity and the 28-Dimensional Bottleneck:**
   While 28 latent features easily capture centered, high-contrast MNIST digits against uniform black backgrounds, they act as a severe information bottleneck for grayscale CIFAR-10. Natural scenes contain cluttered backgrounds, varying lighting, object scale changes, and fine textures. Under a $28\times$ compression ratio ($784 \rightarrow 28$) trained purely with unsupervised MSE loss, all three models prioritize encoding broad background brightness over fine object boundaries, capping linear classification accuracy near ~29%.

3. **PSNR vs. Perceptual Sharpness (Why CIFAR-10 Achieves Higher PSNR than MNIST):**
   In Task 1, CIFAR-10 achieves a higher average PSNR (21.48 dB) than MNIST (18.07 dB), despite CIFAR-10 reconstructions appearing visually blurrier. Because PSNR is inversely proportional to Mean Squared Error (MSE), smooth mid-tone gray regions in natural images incur smaller squared pixel errors when averaged than sharp black-to-white transitions ($0.0 \rightarrow 1.0$) along MNIST stroke boundaries. This illustrates that higher pixel-level PSNR does not automatically imply better semantic class separability.

4. **Linear Optimality vs. Neural Optimization on Complex Natural Scenes:**
   On CIFAR-10, Standard PCA slightly outperforms both neural autoencoders in PSNR (21.48 dB vs. 20.99 dB) and 5-fold CV accuracy (29.38% vs. 29.14%), while the Single-Layer AE drops to 19.75 dB. PCA finds the exact global optimum for linear variance preservation, whereas gradient-based training with `ReLU` bottlenecks can suffer from inactive units under tight compression on high-variance natural images. Furthermore, because Logistic Regression is a linear classifier, non-linear features learned by deep networks require either larger latent dimensions or supervised fine-tuning to outperform PCA on complex datasets.
</div>