# Computer Vision for Plant Recognition

A MATLAB implementation of Convolutional Neural Networks for automated plant recognition using the Oxford Flower Dataset. This project demonstrates two distinct computer vision approaches: multi-class flower classification across 17 botanical categories and semantic segmentation for precise plant region identification.

## 🎯 Project Overview

This project implements and compares two CNN architectures for automated plant recognition and analysis:

- **Plant Classification Network**: 17-species flower identification (73.53% accuracy)
- **Plant Segmentation Network**: Binary plant/background separation (95.61% accuracy)

Both networks are built from scratch in MATLAB, demonstrating fundamental computer vision techniques for botanical applications including ecological monitoring, automated plant identification systems, and botanical research.

## 📊 Key Results

| Task | Architecture | Accuracy | Training Time | Applications |
|------|-------------|----------|---------------|--------------|
| **Plant Classification** | 4-block CNN | **73.53%** | 61 minutes | Species identification, botanical surveys |
| **Plant Segmentation** | U-Net style | **95.61%** | <2 minutes | Precision agriculture, plant phenotyping |

### Plant Recognition Applications
- **Botanical Surveys**: Automated species identification in field studies
- **Ecological Monitoring**: Large-scale plant population analysis
- **Precision Agriculture**: Crop identification and health assessment
- **Plant Phenotyping**: Automated measurement of plant characteristics
- **Conservation**: Rare species detection and monitoring

## 🏗️ Architecture Details

### Classification Network
```
Input (256×256×3)
├── Conv Block 1: 32→32 filters + BatchNorm + ReLU + MaxPool
├── Conv Block 2: 64→64 filters + BatchNorm + ReLU + MaxPool  
├── Conv Block 3: 128→128 filters + BatchNorm + ReLU + MaxPool
├── Conv Block 4: 256→256 filters + BatchNorm + ReLU + MaxPool
├── FC Layer: 512 units + Dropout(0.5)
├── FC Layer: 256 units + Dropout(0.5)
└── Output: 17 classes + Softmax
```

### Segmentation Network (U-Net Style)
```
Encoder:
├── Conv: 32 filters + BatchNorm + ReLU + MaxPool
├── Conv: 64 filters + BatchNorm + ReLU + MaxPool
├── Bridge: 128 filters + BatchNorm + ReLU

Decoder:
├── TransposeConv: 64 filters + Conv + BatchNorm + ReLU
├── TransposeConv: 32 filters + Conv + BatchNorm + ReLU
└── Output: 2 classes (flower/background) + Softmax
```

## 🚀 Getting Started

### Prerequisites
- MATLAB R2020b or later
- Deep Learning Toolbox
- Computer Vision Toolbox
- Image Processing Toolbox

### Dataset Setup
1. **Oxford Flower Dataset**: Download the 17-category flower dataset
   - Organise into folder structure: `17flowers/[category_name]/[images]`
   - 80 images per category, 1,360 total images

2. **DaffodilSeg Dataset**: Download the segmentation subset
   - Place images in: `daffodilSeg/ImagesRsz256/`
   - Place labels in: `daffodilSeg/LabelsRsz256/`
   - 71 daffodil images with pixel-level annotations

### Running the Code

#### Classification
```matlab
% Run flower classification
classification.m
```

#### Segmentation  
```matlab
% Run flower segmentation
segmentation.m
```

### Training Configuration

#### Classification Parameters
- **Optimiser**: SGDM with momentum
- **Learning Rate**: 0.001 (decay: 0.1 every 10 epochs)
- **Batch Size**: 16
- **Epochs**: 30
- **Regularisation**: L2 (0.0001) + Dropout (0.5)
- **Data Augmentation**: Rotation (±20°), translation (±10px), scaling (0.9-1.1), reflection

#### Segmentation Parameters
- **Optimiser**: SGDM
- **Learning Rate**: 0.001
- **Batch Size**: 8
- **Epochs**: 15
- **Training Split**: 80% train, 20% validation

## 📈 Results Analysis

### Classification Performance
- **Overall Accuracy**: 73.53%
- **Training Convergence**: Rapid early improvement, stable final 10 epochs
- **Challenge Areas**: Visually similar species (dandelions vs buttercups)
- **Strong Performance**: Distinctive flowers (daisies, fritillaries)

### Segmentation Performance
- **Validation Accuracy**: 95.61%
- **Dice Coefficient**: 0.87
- **Training Efficiency**: Converged in 15 epochs without overfitting
- **Strengths**: Clean flower/background separation, robust to lighting variations
- **Challenges**: Similar colors between flowers and foliage

### Comparative Analysis
The segmentation task significantly outperformed classification despite using:
- **95% fewer training images** (71 vs 1,360)
- **97% less training time** (<2 min vs 61 min)
- **Simpler architecture** (U-Net vs deep 4-block CNN)

This demonstrates that **binary segmentation is inherently simpler** than fine-grained multi-class classification, benefiting from:
1. Spatial pixel coherence
2. Simplified decision boundaries
3. Skip connections preserving spatial information
4. More efficient feature learning

## 🔧 Implementation Features

### Data Augmentation
- Random rotation, translation, scaling
- Horizontal reflections
- Improved generalisation with limited data

### Network Design
- **Batch normalisation** for training stability
- **Dropout regularisation** to prevent overfitting
- **Progressive filter doubling** for hierarchical feature learning
- **Skip connections** in segmentation for spatial preservation

### Evaluation Metrics
- **Classification**: Accuracy, confusion matrix, per-class performance
- **Segmentation**: Pixel accuracy, Dice coefficient, visual inspection

## 📁 File Structure

```
computer-vision-plant-recognition/
├── classification.m           # Multi-species plant classification
├── segmentation.m            # Plant region segmentation  
├── Mills_CNN_Paper.pdf       # Detailed research paper
├── README.md                 # This file
└── results/
    ├── classnet.mat          # Trained classification model
    ├── segmentnet.mat        # Trained segmentation model
    └── figures/              # Training plots and results
```

## 🎯 Key Insights

1. **Task Complexity**: Binary segmentation achieved higher accuracy than multi-class classification
2. **Data Efficiency**: U-Net architecture extremely effective with limited training data
3. **Spatial Information**: Pixel-level tasks benefit from spatial coherence
4. **Architecture Matching**: U-Net's encoder-decoder design ideal for segmentation
5. **Resource Requirements**: Segmentation required significantly fewer computational resources

## 🚀 Future Enhancements

### Classification Improvements
- Transfer learning from pre-trained networks (ResNet, VGG)
- Advanced data augmentation techniques
- Attention mechanisms for fine-grained features
- Multi-scale feature fusion

### Segmentation Enhancements
- Deeper U-Net with additional skip connections
- Attention gates for better feature localisation
- Multi-class segmentation (flowers, leaves, stems)
- Real-time inference optimisation

### General Improvements
- Cross-dataset evaluation
- Ensemble methods
- Mobile-optimised architectures
- Automated hyperparameter tuning

## 📖 Technical Paper

For detailed methodology, experimental setup, and comprehensive analysis, see the included research paper: **[Mills_CNN_Paper.pdf](./Mills_CNN_Paper.pdf)**

The paper includes:
- Complete architecture diagrams
- Training curves and convergence analysis
- Confusion matrices and error analysis
- Comparative evaluation methodology
- Statistical significance testing

## 🏆 Benchmarks

| Method | Dataset | Accuracy | Reference |
|--------|---------|----------|-----------|
| **This Work (Classification)** | Oxford 17 | **73.53%** | - |
| Nilsback & Zisserman (Shape) | Oxford 17 | 71.8% | CVPR 2006 |
| Nilsback & Zisserman (Color) | Oxford 17 | 73.7% | CVPR 2006 |
| Nilsback & Zisserman (Combined) | Oxford 17 | 81.3% | CVPR 2006 |
| **This Work (Segmentation)** | DaffodilSeg | **95.61%** | - |

## 📝 Citation

If you use this work in your research, please cite:

```bibtex
@article{mills2024plant,
  title={Computer Vision for Plant Recognition: Comparative Analysis of CNN Architectures},
  author={Mills, Robert},
  journal={Computer Vision Research},
  year={2024},
  institution={Nottingham University}
}
```

## 📄 License

This project is developed for educational purposes as part of COMP3007/COMP4106 Computer Vision coursework.

## 👨‍💻 Author

**Robert Mills** - Nottingham University
- Computer Vision for Botanical Applications
- Plant Recognition and Deep Learning Research

---

*This implementation demonstrates the effectiveness of computer vision techniques for automated plant recognition, highlighting how different CNN architectures suit different botanical analysis tasks. The comparative study reveals important insights about applying deep learning to plant identification and precision agriculture applications.*
