# PCA-Based Face Recognition and Identification

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the datasets in:

```text
data/att_faces/
data/caltech101/101_ObjectCategories/
```

## Execution

Run all commands from the repository root.

### Part 1: PCA Analysis

```bash
python -m src.part1.pca
python -m src.part1.reconstruction
python -m src.part1.latent_analysis
python -m src.part1.representation_analysis
python -m src.part1.error_analysis
python -m src.part1.eigenface_manipulation
```

### Part 2: Recognition and Identification

```bash
python -m src.part2.face_recognition
python -m src.part2.face_identification
python -m src.part2.classification_analysis
```

### Bonus: KNN Classification

```bash
python -m src.bonus.classification_geometry
python -m src.bonus.bonus_identification
```

## Results

| Method | Accuracy |
|---|---:|
| PCA face recognition | 95.29% |
| Logistic Regression identification | 97.14% |
| KNN identification | 95.71% |

Face recognition uses 120 faces and 50 Caltech-101 non-faces. 
Face identification uses 280 training faces and 70 test faces.

Generated figures are stored in `results/`.