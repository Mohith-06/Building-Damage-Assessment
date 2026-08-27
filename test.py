import os
import sys
import importlib

import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    ConfusionMatrixDisplay
)


# ============================================================
# FIX OLD PACKAGE NAME
# DO NOT CHANGE dataset_loader.py
# ============================================================

import xbd_datasets

sys.modules["xbd_dataset"] = xbd_datasets

# Make old imports such as:
# from xbd_dataset.parser import read_json
# work with the current xbd_datasets folder.

for module_name in [
    "parser",
    "pair_generator",
    "cropper",
    "transforms",
    "preprocessing",
    "utils",
    "dataset_loader"
]:

    try:
        module = importlib.import_module(
            f"xbd_datasets.{module_name}"
        )

        sys.modules[
            f"xbd_dataset.{module_name}"
        ] = module

    except ModuleNotFoundError:
        pass


# ============================================================
# NOW IMPORT YOUR EXISTING DATASET LOADER
# ============================================================

from xbd_datasets.dataset_loader import BuildingDamageDataset

from models.siamese_classifier import SiameseClassifier


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device :", device)


# ============================================================
# TEST DATASET
# ============================================================

test_image_folder = "dataset/test/images"
test_label_folder = "dataset/test/labels"

print("Test image folder :", test_image_folder)
print("Test label folder :", test_label_folder)


if not os.path.exists(test_image_folder):

    raise FileNotFoundError(
        f"Test image folder not found: {test_image_folder}"
    )


if not os.path.exists(test_label_folder):

    raise FileNotFoundError(
        f"Test label folder not found: {test_label_folder}"
    )


# ============================================================
# DATASET
# ============================================================

test_dataset = BuildingDamageDataset(

    image_folder=test_image_folder,

    label_folder=test_label_folder

)

print("Test samples :", len(test_dataset))


# ============================================================
# DATALOADER
# ============================================================

test_loader = DataLoader(

    test_dataset,

    batch_size=32,

    shuffle=False,

    num_workers=0

)


# ============================================================
# MODEL
# ============================================================

model = SiameseClassifier(

    num_classes=4,

    pretrained=False

).to(device)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

model_path = "checkpoints/siamese_classifier_best.pth"


if not os.path.exists(model_path):

    raise FileNotFoundError(
        f"Model not found: {model_path}"
    )


model.load_state_dict(

    torch.load(
        model_path,
        map_location=device
    )

)

model.eval()

print("Model loaded successfully!")


# ============================================================
# CLASS NAMES
# ============================================================

class_names = [

    "No Damage",

    "Minor Damage",

    "Major Damage",

    "Destroyed"

]


# ============================================================
# PREDICTIONS
# ============================================================

all_labels = []

all_predictions = []


with torch.no_grad():

    for pre_images, post_images, labels in test_loader:

        pre_images = pre_images.to(device)

        post_images = post_images.to(device)

        labels = labels.to(device)


        outputs = model(

            pre_images,

            post_images

        )


        predictions = torch.argmax(

            outputs,

            dim=1

        )


        all_labels.extend(

            labels.cpu().numpy()

        )


        all_predictions.extend(

            predictions.cpu().numpy()

        )


# ============================================================
# NUMPY ARRAYS
# ============================================================

all_labels = np.array(all_labels)

all_predictions = np.array(all_predictions)


print()

print(
    "Total test samples :",
    len(all_labels)
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    all_labels,

    all_predictions,

    labels=[0, 1, 2, 3]

)


print()

print("=" * 60)

print("CONFUSION MATRIX")

print("=" * 60)

print(cm)


# ============================================================
# CREATE REPORTS FOLDER
# ============================================================

os.makedirs(

    "reports",

    exist_ok=True

)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=class_names

)


fig, ax = plt.subplots(

    figsize=(8, 6)

)


disp.plot(

    ax=ax,

    cmap="Blues",

    values_format="d"

)


plt.title(

    "Building Damage Classification - Confusion Matrix"

)


plt.tight_layout()


plt.savefig(

    "reports/confusion_matrix.png",

    dpi=300

)


plt.close()


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(

    all_labels,

    all_predictions

)


precision = precision_score(

    all_labels,

    all_predictions,

    average="macro",

    zero_division=0

)


recall = recall_score(

    all_labels,

    all_predictions,

    average="macro",

    zero_division=0

)


f1 = f1_score(

    all_labels,

    all_predictions,

    average="macro",

    zero_division=0

)


# ============================================================
# RESULTS
# ============================================================

print()

print("=" * 60)

print("DAMAGE CLASSIFICATION RESULTS")

print("=" * 60)

print()

print(
    f"Accuracy  : {accuracy:.4f}"
)

print(
    f"Precision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1 Score  : {f1:.4f}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()

print("=" * 60)

print("CLASSIFICATION REPORT")

print("=" * 60)

print()


print(

    classification_report(

        all_labels,

        all_predictions,

        labels=[0, 1, 2, 3],

        target_names=class_names,

        zero_division=0

    )

)


# ============================================================
# DONE
# ============================================================

print()

print("=" * 60)

print("EVALUATION COMPLETED")

print("=" * 60)

print()

print(
    "Confusion matrix saved to:"
)

print(
    "reports/confusion_matrix.png"
)