# Dataset
We used the NCT-CRC-HE-100K dataset by Kather, Halama, and Marx (2018), from Zenodo:
https://zenodo.org/records/1214456?preview_file=NCT-CRC-HE-100K.zip

- #### Training Dataset: NCT-CRC-HE-100K.zip
- #### Testing/Validation Dataset: CRC-VAL-HE-7K.zip

# File Structure and Description
```text
Colorectal-Tissue-Classification-and-Unfamiliar-Tissue-Identification
├── data/
│   ├── CRC-VAL-HE-7K.zip
│   ├── CRC-VAL-HE-7K/                 # Extracted validation images
│   ├── CRC-VAL-HE-7K-jpg/             # Validation images converted to JPEG
│   ├── NCT-CRC-HE-100K.zip
│   ├── NCT-CRC-HE-100K/               # Extracted training images
│   └── NCT-CRC-HE-100K-jpg/           # Training images converted to JPEG
├── models/
│   └── unknown_MUC.pt                 # Saved model checkpoint created by model.ipynb and imported by project.ipynb
├── src/
│   ├── classification-model/
│   │   ├── convert_jpeg.ipynb         # Convert dataset from .tif format to .jpeg and compresses file size
│   │   ├── eval.py                    # helper functions for plotting model training results, such as confusion matrix and roc curve
│   │   ├── model.ipynb                # notebook that trains and validates CNN model while leaving MUC class out and saves the trained model to models/unknown_MUC.pt
│   │   ├── model.py                   # helper functions for training, validating and making inferences with with ResNet18 CNN model
│   │   └── preprocess.py              # helper functions for creating dataset and splitting into train and validation sets
│   └── exploratory-analysis/
│       └── exploratory_analysis.ipynb # notebook that explores dataset class distributions, samples of different class + visual patterns, and color content
├── project.ipynb                      # Project showcase using model created in model.ipynb and a subsample of the test data
├── README.md
└── .gitignore
```
