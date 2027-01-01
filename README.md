# Language Driven Integrated Spectral Spatial Mamba for Roof Top Material Identification Using Hyperspectral Remote Sensing Image Classification.
## Description
This notebook implements a Language-Driven Integrated Spectral-Spatial Mamba model for rooftop material and land cover classification from hyperspectral images. A dual-branch embedding extracts spectral and spatial information, which separate Mamba blocks then model and a gated fusion module combines into 512-dimensional visual features. These features are matched with CLIP text embeddings of attribute-based class descriptions, and each pixel is assigned to the most similar class. The outputs are classification maps, per-class accuracy, Overall Accuracy (OA), Average Accuracy (AA) and the Kappa coefficient.
## How to Use
Open LangMamba_Rooftop_HSI.ipynb in a Python environment with a GPU (such as Google Colab), and install the required packages: PyTorch, Transformers, NumPy, SciPy, scikit-learn and Matplotlib. Place PaviaU.mat and PaviaU_gt.mat in the same folder as the notebook, then run all cells in order. An internet connection is needed on the first run to download the CLIP model. The notebook saves the trained weights as best_model.pt and the classification maps as classification_maps.png. To use another dataset, update the file paths, data keys, class names, attribute descriptions and colours in the configuration cell.
## Requirements
Python >= 3.8
numpy
scipy
scikit-learn
matplotlib
torch
torchvision
h5py
spectral
einops
tqdm
## Methodology
![Roof Top Material Identification ](123.png)
