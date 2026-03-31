# 🚗 AIML Capstone Project — Car Object Detection & Recognition

> A full-scale Computer Vision capstone project: **196-class car classification** with custom CNNs and VGG16 transfer learning, **car segmentation** with MobileNet U-Net, and **object detection** with RCNN, Faster RCNN (MXNet + PyTorch), and YOLO — plus an optional Tkinter desktop UI. Built by Group 3.

---

**Created:** August 26, 2023

---

## 📁 Project Structure

```
stanford-cars-detection-segmentation/
│
├── Capstone_project_car_detection_Group3_Final-2.ipynb   # Main Jupyter Notebook
├── Capstone_project_car_detection_Group3_Final-2.html    # HTML export
│
├── Car Images/
│   ├── Train Images/          # 8,144 training car images (196 classes)
│   └── Test Images/           # 8,041 test car images (196 classes)
│
├── Annotations/
│   ├── Train Annotations.csv  # Bounding box coordinates for train images
│   └── Test Annotation.csv    # Bounding box coordinates for test images
│
├── Model_1.h5                 # Basic CNN — 196 classes, 100×100 grayscale
├── Model_1_encoder.pkl
├── Model_2.h5                 # Basic CNN — 3 classes, 200×200 edge-filtered
├── Model_2_encoder.pkl
├── Model_3.h5                 # Basic CNN — 3 classes, 200×200 RGB
├── Model_3_encoder.pkl
├── Model_F1.h5                # Fine-tuned CNN (GridSearchCV) — 3 classes
├── Model_T1.h5                # VGG16 Transfer Learning — 3 classes
├── Model_T1_encoder.pkl
├── Model_T2.h5                # VGG16 Transfer Learning — 196 classes
├── Model_T2_encoder.pkl
├── Unet_Seg1.h5               # MobileNet U-Net segmentation model
├── Model_OD1.h5               # RCNN object detection classifier (VGG16)
├── FasterRCNN_model_Trained_final.pth   # Trained Faster RCNN (PyTorch)
│
└── README.md
```

---

## 🗂️ Project Overview

| Milestone | Focus | Score |
|-----------|-------|-------|
| Milestone 1 | Data prep, EDA, bounding box display, basic CNN | 40 pts |
| Milestone 2 | Fine-tuning, U-Net segmentation, RCNN / Faster RCNN / YOLO, pickle | 60 pts |
| Milestone 3 | Tkinter desktop UI (optional) | Bonus |
| **Total** | | **100 pts** |

---

## 📊 Dataset: Stanford Cars Dataset

- **Total images:** 16,185
- **Classes:** 196 (Make × Model × Year, e.g. *2012 Tesla Model S*, *2012 BMW M3 Coupe*)
- **Train images:** 8,144 | **Test images:** 8,041 (~50:50 split per class)
- **Annotations:** Bounding box coordinates (X1, Y1, X2, Y2) per image

> Original source: [Kaggle — Stanford Car Dataset by Classes Folder](https://www.kaggle.com/jutrera/stanford-car-dataset-by-classes-folder)  
> Reference: Krause et al., *3D Object Representations for Fine-Grained Categorisation*, ICCV 2013.

### EDA Highlights (from notebook)
- **Most represented brand:** Chevrolet | **Least:** Maybach
- **Most common model year:** 2012; pre-2007 models are underrepresented
- **Most common car type:** Sedan (21 distinct types total)
- **Class balance:** Generally balanced ~50:50 train/test, except *Hyundai Accent Sedan 2012* (fewer samples)
- **Image sizes:** Range from 1.34 KB to 8 MB — requires normalisation before training

---

## 🔧 Milestone 1 — Data Preparation & Basic CNN (40 pts)

### Custom Classes & Utilities

```python
IdentityMetadata(base, name, file)    # Stores image path and class metadata
CarImgManipulation                    # Loads, crops, scales, flips, rotates images
```

### Metadata Schema (16 columns)

| Column | Description |
|--------|-------------|
| `img_name` | Image filename |
| `img_path` | Full image path |
| `img_class` | Human-readable class name |
| `Class` | Numeric class label (0–195) |
| `X1, Y1, X2, Y2` | Bounding box coordinates |
| `img_width, img_height` | Derived bounding box dimensions |
| `brand, year, car_type` | Derived from class name |
| `img_size` | File size in KB |
| `type` | `'train'` or `'test'` |

### Data Augmentation
- Synthetic images generated via rotations: **0°, +15°, −15°** → 3× data per image (6× when combined with flip)
- RGB and grayscale variants (strategies: `mean`, `min`, `max`)
- Edge-filtered images using Canny/Sobel

### CNN Models (Milestone 1)

| Model | Classes | Input | Architecture | Optimizer | Accuracy |
|-------|---------|-------|-------------|-----------|----------|
| **Model_1** | 196 | 100×100 grayscale (mean) | Custom CNN + Dense[256, 256] | Adam lr=0.001 | Limited (sparse 196-class) |
| **Model_2** | 3 | 200×200 grayscale + edge filter | Custom CNN + Dense[128] | Nadam lr=0.001 | 93% train / 76% test |
| **Model_3** | 3 | 200×200 RGB | Custom CNN + Dense[128] | Adam lr=0.001 | 96% train / ~80% test |

> Selected 3-class subset: classes **1, 2, 46**

---

## 🔧 Milestone 2 — Fine-tuning, Segmentation & Object Detection (60 pts)

### Fine-tuned & Transfer Learning Models

| Model | Type | Classes | Input | Notes |
|-------|------|---------|-------|-------|
| **Model_F1** | CNN + GridSearchCV | 3 | 200×200 RGB | Best params from `param_grid` search over `dense_layer_nodes`, `spatial_dropout`, `learning_rate` |
| **Model_T1** | VGG16 Transfer Learning | 3 | 200×200 RGB | Adam lr=0.0001; most stable training curve; ~96% train accuracy |
| **Model_T2** | VGG16 Transfer Learning | 196 | 200×200 RGB | 41% train / 24% test — shows transfer learning value at scale |

### Segmentation — `Unet_Seg1` (MobileNet U-Net)

```
Input (224×224×3)
  → MobileNet Encoder (ImageNet weights, frozen)
  → U-Net Decoder (UpSampling2D + Conv2D + skip connections)
  → Output mask (28×28×1)

Loss: Binary Crossentropy + Dice Coefficient
Metric: Dice Coefficient
Epochs: 20 | Batch: 32 | Validation split: 20%
Result: ~83% Dice Coefficient on both train and test
```

### Object Detection Models

| Model | Approach | Framework | Training | Notes |
|-------|----------|-----------|---------|-------|
| **Model_OD1** | RCNN (region proposals + VGG16 classifier) | Keras/TF | Trained (100 train, 20 test samples) | 97% train / 94% test on foreground vs background |
| **Faster RCNN (pretrained)** | Faster RCNN ResNet50-FPN | MXNet (GluonCV) | Pre-trained on VOC | Filters class 6 (car); no additional training |
| **YOLO (pretrained)** | YOLO | OpenCV | Pre-trained | Filters `car` class; highest confidence box selected |
| **Faster RCNN (trained)** | fasterrcnn_resnet50_fpn | PyTorch | Fine-tuned (2 epochs, 100 samples, 224×224) | Custom `CustomDataset` + `DataLoader`; saved as `.pth` |

#### RCNN Pipeline
```
Input image
  → Selective Search / CarImgManipulation region proposals
  → IoU filtering (positive ≥ 0.7, negative ≤ 0.5)
  → VGG16 classifier → foreground / background
  → Highest-confidence bounding box returned
```

### Model Serialisation (Milestone 2, Step 3)
```python
save_models(model_t1,  oh_encoder_m3, "Model_T1")      # → Model_T1.h5 + .pkl
save_models(model_seg1, None,         "Unet_Seg1", False)  # → Unet_Seg1.h5
save_models(model_od1,  None,         "Model_OD1", save_encoder=False)
torch.save({'model_state_dict': ..., 'optimizer_state_dict': ...},
           'FasterRCNN_model_Trained_final.pth')
```

---

## 🖥️ Milestone 3 — Tkinter Desktop UI (Optional)

A `CarDetectionApp` built with **Tkinter** that:
- Lets the user **browse and select** a car image
- Runs **4 detections simultaneously**: RCNN bounding box, Faster RCNN bounding box, YOLO bounding box, U-Net segmentation mask
- Displays **original image + all overlays** side-by-side
- Predicts and shows **car class name** using VGG16 classification model (Model_T1, 196 classes)

---

## 🛠️ Tech Stack

```
tensorflow / keras      # CNN, VGG16, MobileNet U-Net, model training
torch / torchvision     # Faster RCNN (fasterrcnn_resnet50_fpn), PyTorch training
mxnet / gluoncv         # Pre-trained Faster RCNN (faster_rcnn_resnet50_v1b_voc)
opencv-contrib-python   # YOLO, image processing, bounding box drawing
scikit-learn            # GridSearchCV, OneHotEncoder, classification_report
pandas / numpy          # Metadata management, array operations
matplotlib / seaborn    # EDA plots, confusion matrices, training history
PIL / Pillow            # Image loading, bounding box drawing (ImageDraw)
tqdm                    # Progress bars for dataset generation loops
tkinter                 # Desktop UI (Milestone 3)
pickle                  # Encoder serialisation
```

---

## ⚙️ Setup & Usage

```bash
# Clone the repository
git clone https://github.com/<your-username>/capstone-car-detection.git
cd capstone-car-detection

# Install dependencies
pip install tensorflow torch torchvision mxnet gluoncv opencv-contrib-python \
            scikit-learn pandas numpy matplotlib seaborn Pillow tqdm jupyter

# Launch the notebook
jupyter notebook Capstone_project_car_detection_Group3_Final-2.ipynb
```

> **Google Colab users:** Update the `drive_mount` path in the data import cells to point to your shared workspace folder.

### Loading Saved Models

```python
from tensorflow.keras.models import load_model
import pickle

# Load classification model
classification_model = load_model('Model_T1.h5')
with open('Model_T1_encoder.pkl', 'rb') as f:
    encoder = pickle.load(f)

# Load segmentation model
segmentation_model = generate_unet_model(224, 224, 28, 28)
segmentation_model.load_weights('Unet_Seg1.h5')

# Load PyTorch Faster RCNN
checkpoint = torch.load('FasterRCNN_model_Trained_final.pth')
model.load_state_dict(checkpoint['model_state_dict'])
```

---

## 📈 Model Performance Summary

| Model | Task | Classes | Train Acc | Test Acc | Notes |
|-------|------|---------|-----------|----------|-------|
| Model_1 | Classification | 196 | Low | Low | Baseline — sparse 196-class output |
| Model_2 | Classification | 3 | 93% | 76% | Edge-filtered grayscale |
| Model_3 | Classification | 3 | 96% | ~80% | RGB — slight overfitting |
| Model_F1 | Classification | 3 | 95% | ~80% | GridSearchCV tuned |
| Model_T1 | Classification | 3 | ~96% | High | VGG16 TL — most stable |
| Model_T2 | Classification | 196 | 41% | 24% | VGG16 TL — 196-class challenge |
| Unet_Seg1 | Segmentation | — | 83% Dice | 83% Dice | MobileNet U-Net |
| Model_OD1 | Object Detection | fg/bg | 97% | 94% | RCNN + VGG16 |
| Faster RCNN (pretrained) | Object Detection | car | — | Good | MXNet, no fine-tuning |
| YOLO (pretrained) | Object Detection | car | — | Good | OpenCV, highest-confidence box |
| Faster RCNN (trained) | Object Detection | car | — | — | PyTorch, 2 epochs, 100 samples |

---

## 📋 Submission Checklist

- [x] `.ipynb` notebook with all Milestone 1, 2 (and 3) steps and outputs
- [x] `.html` export of the notebook
- [x] All models saved (`.h5`, `.pkl`, `.pth`)
- [x] Interim and Final reports included
- [x] No plagiarism

---

## 📚 References

- Stanford Cars Dataset: Krause et al., ICCV 2013 — [Kaggle link](https://www.kaggle.com/jutrera/stanford-car-dataset-by-classes-folder)
- Object Detection overview: [Great Learning blog](https://www.mygreatlearning.com/blog/object-detection-using-tensorflow/)
- YOLO with OpenCV: [Great Learning blog](https://www.mygreatlearning.com/blog/yolo-object-detection-using-opencv/)
- GluonCV Faster RCNN: `faster_rcnn_resnet50_v1b_voc` (pretrained on PASCAL VOC)

---

## 📄 License

This project was completed as part of the **Great Learning AIML Programme** Capstone.  
Educational use only.

---

*Made with 🚗 and Python — Group 3*
