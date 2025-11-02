# 🦷 DentAI Vision

## AI-Powered Dental Diagnosis: A Two-Stage Deep Learning Framework for Automated Caries Detection and Tooth Classification

**Institution:** Al Akhawayn University – School of Science and Engineering
**Internship Host:** NeuroDental (Rabat, Morocco)
**Student:** Hamza Belgacem
**Supervisors:** Mr. Tarik El Haddaoui & Dr. Omar Iraqi Houssaini

---

## 📘 Overview

This project presents **DentAI Vision**, an AI-assisted diagnostic pipeline for **automated dental analysis** using **panoramic X-rays**. The system combines:

* **YOLOv11m** for tooth detection, FDI-based numbering, ROI extraction, and impacted tooth identification.
* **Mask R-CNN (ResNet50-FPN)** for pixel-level caries segmentation.

The models work together to produce annotated X-ray outputs, tooth-level summaries, and an interactive **Gradio** web interface.

---

## 🧠 System Architecture

The pipeline includes two main stages:

1. **YOLOv11m Detection**

   * Detects and enumerates teeth following the FDI system.
   * Identifies impacted teeth.
   * Extracts the dentition ROI for segmentation.

2. **Mask R-CNN Segmentation**

   * Performs pixel-level segmentation of carious lesions.
   * Maps masks back to the original X-ray.
   * Associates lesions with the correct tooth numbers.

3. **Post-Processing and Summary**

   * Removes duplicate detections (IoU filtering).
   * Categorizes teeth as **Healthy**, **Carious**, **Impacted**, or **Impacted + Carious**.
   * Generates annotated overlays and structured diagnostic summaries.

---

## 🗂️ Repository Structure

```
FINAL_PROJECT/
│
├── Images/                # Example X-rays and output visuals
├── models/                # Trained model weights
│   ├── yolo_model.pt
│   └── mrcnn_model.pth
│
├── venv/                  # Local virtual environment (ignored in .gitignore)
├── pipeline.py            # Full YOLO + Mask R-CNN + Gradio pipeline
├── requirements.txt       # Required dependencies
└── README.md              # Project documentation
```

---

## 📊 Datasets

| Dataset         | Purpose               | Description                                                                                  |
| --------------- | --------------------- | -------------------------------------------------------------------------------------------- |
| **DENTEX 2023** | Tooth & ROI detection | MICCAI 2023 challenge dataset annotated with tooth enumeration and anomalies.                |
| **DC1000**      | Caries segmentation   | 1000 high-res X-rays annotated with pixel-level caries masks; used 597 fully labeled images. |

---

## ⚙️ Model Training Summary

| Model                     | Task                                 | Dataset     | Image Size | Key Metrics                                   |
| ------------------------- | ------------------------------------ | ----------- | ---------- | --------------------------------------------- |
| YOLOv11m                  | Tooth detection, ROI, impacted teeth | DENTEX 2023 | 640×640    | Precision = 0.91, Recall = 0.91               |
| Mask R-CNN (ResNet50-FPN) | Caries segmentation                  | DC1000      | 1024×1024  | F1 = 0.877, Precision = 0.905, Recall = 0.850 |

Loss Function: **Hybrid (Focal + Dice)**
Augmentations: **Flip, Rotation, CLAHE, Blur, Elastic Deformation**

---

## 🧩 Pipeline Workflow

1. **Image Upload** → User uploads panoramic X-ray.
2. **YOLO Detection** → Detects and numbers all teeth; identifies impacted teeth; extracts ROI.
3. **ROI Processing** → Crops and resizes ROI to 1024×1024.
4. **Mask R-CNN Segmentation** → Detects and segments caries regions.
5. **Mapping & Association** → Maps caries masks to corresponding teeth.
6. **Annotation & Summary** → Generates diagnostic overlays and reports.

**Visualization Legend:**

* 🟢 Healthy teeth
* 🟠 Carious teeth
* 🟡 Impacted teeth
* 🔴 Impacted + Carious
* 🟣 Segmented caries region

---

## 💻 How to Run

```bash
# 1. Create a virtual environment
python3 -m venv venv
source venv/bin/activate    # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Gradio interface
python pipeline.py
```

Gradio will open a local link in your browser to upload X-rays and view the analysis.

---

## 📦 Requirements

```
torch>=2.0
torchvision
ultralytics
opencv-python
numpy
matplotlib
gradiolbumentations
Pillow
```

---

## 📦 Model Weights

The trained models used in this project are available on **Hugging Face** for download:

| Model | Description | Download Link |
|--------|--------------|----------------|
| `yolo_model.pt` | YOLOv11m for tooth detection, FDI-based enumeration, ROI extraction, and impacted tooth classification | [Download from Hugging Face](https://huggingface.co/Mizos1134/DentAI_Models/resolve/main/yolo_model.pt) |
| `mrcnn_model.pth` | Mask R-CNN (ResNet50-FPN) for dental caries segmentation | [Download from Hugging Face](https://huggingface.co/Mizos1134/DentAI_Models/resolve/main/mrcnn_model.pth) |

> **Usage instructions:**
> 1. Download both model files from the links above.  
> 2. Place them inside the `models/` directory in your local project folder.  
> 3. Run the system using:
>    ```bash
>    python pipeline.py
>    ```
> 4. The pipeline will automatically load the models and launch the Gradio interface.

---


## 📈 Performance Summary

| Module               | Precision | Recall | F1-score |
| -------------------- | --------- | ------ | -------- |
| YOLO Tooth Detection | 0.928     | 0.944  | 0.936    |
| ROI Detection        | 0.996     | 1.000  | 0.998    |
| Impacted Teeth       | 0.805     | 0.812  | 0.808    |
| Mask R-CNN (Caries)  | 0.905     | 0.850  | 0.877    |

---

## 🚀 Future Work

* Extend detection to periapical lesions, fillings, and bone anomalies.
* Integrate full pipeline into **NeuroDental’s DentalEvolution** software.
* Increase dataset diversity for improved generalization.
* Deploy API for cloud-based or mobile clinical integration.

---

## 🧾 Citation

> Belgacem, H. (2025). *AI-Powered Dental Diagnosis: A Two-Stage Deep Learning Framework for Automated Caries Detection and Tooth Classification.*
> Al Akhawayn University, School of Science and Engineering.

---

## 🏁 Acknowledgements

Special thanks to **Mr. Tarik El Haddaoui**, **Dr. Omar Iraqi Houssaini**, and the **NeuroDental** team for their guidance and technical supervision throughout the project.
