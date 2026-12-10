# ResNet-50 Transfer Learning on CIFAR-10 / CIFAR-100

A complete, optimized **PyTorch** implementation utilizing a pretrained **ResNet-50** architecture for image classification on the **CIFAR-10** (or CIFAR-100) dataset. 

This repository compares three distinct neural network freezing strategies for transfer learning, implements validation early stopping, learning rate hyperparameter tuning, confusion matrices, classification reports, and test inference.

---

## 🚀 Key Features

* **Three Freezing Strategies Compared:**
  * **Fully Frozen:** Only the final classifier header (FC layer) is trainable.
  * **Partially Frozen:** The early convolution blocks are frozen while the deep residual blocks (`layer3` and `layer4`) and the FC header are fine-tuned.
  * **Fully Trainable:** The entire ResNet-50 network is trainable to fully adapt to the CIFAR distribution.
* **Stable Batch Normalization:** Explicitly keeps frozen layer BatchNorm blocks in evaluation mode during training to maintain stable pre-trained ImageNet running statistics.
* **Hyperparameter Tuning:** Automated learning rate candidate search evaluating the best checkpointed epoch validation accuracy.
* **Early Stopping & Checkpoint Saving:** Monitors validation loss, saving the best-performing weights and terminating training early if validation loss plateaus.
* **Robust Hardware & Environment Fallbacks:**
  * **Windows Multiprocessing Support:** Dynamically handles `NUM_WORKERS` depending on the operating system (`0` on Windows to prevent multiprocessing hangs, `2` on Colab/Linux).
  * **Flexible Progress Bars:** Automatically detects whether it is running inside an interactive notebook (using `tqdm.notebook` for inline HTML bars) or a standard terminal (using text `tqdm` progress bars).

---

## 📁 Repository Structure

* `resnet50_transfer_learning_cifar_colab.ipynb` - The primary PyTorch Jupyter notebook (Google Colab ready).
* `.gitignore` - Standard configuration ignoring dataset directories and weight checkpoints to keep the repository lightweight.

---

## 🛠️ Getting Started

### Google Colab (Recommended)
1. Upload the `.ipynb` file to your Google Drive or open it directly from your GitHub account.
2. Under **Runtime** > **Change runtime type**, select **T4 GPU** (or any available GPU accelerator).
3. Run all cells. The notebook defaults to the full comparison when CUDA is available. Runtime depends on your accelerator and download speed.

### Local Execution (CPU / GPU)
1. Clone the repository:
   ```bash
   git clone https://github.com/ik123a/resnet50-transfer-learning-cifar.git
   cd resnet50-transfer-learning-cifar
   ```
2. Install the dependencies:
   ```bash
   python -m pip install "torch>=2.0" torchvision seaborn scikit-learn tqdm pandas matplotlib
   ```
3. Open the notebook in Jupyter or VS Code. A notebook is not a Python script; do not invoke it as `python notebook.ipynb`. Without CUDA, the notebook uses a smaller real-data run by default, which still downloads CIFAR and pretrained weights.

## Offline verification

```sh
python scripts/smoke_notebook.py
```

The smoke script executes the actual notebook, except its dependency-install cell, on generated inputs with randomly initialized weights and temporary checkpoints. It verifies training, reporting, and checkpoint loading for all three modes. No datasets or weights are downloaded and its scores are not an accuracy benchmark.

For a real experiment, the notebook reports metrics for all three modes and selects the final example model using validation loss, not the held-out test score. No published winner, training time, or accuracy is claimed here.

## 💳 License
No LICENSE file has been added to this repository yet, so no license is currently granted. Add one before reusing this code.
