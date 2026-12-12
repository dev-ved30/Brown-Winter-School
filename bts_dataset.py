"""ZTF Bright Transient Survey (BTS) dataset for the multimodal classifier exercise (Exercise.ipynb).

Each source gives the model one input per branch:

    light_curve  (n_obs, 5)   days since first detection, magnitude, magnitude
                              error, band wavelength (µm), photflag
    context      (30,)        galactic position, WISE magnitudes and colours,
                              plus the metadata from the latest alert
    image        (3, 63, 63)  ZTF g/r/i reference cutouts

Adapted from `oracle/custom_datasets/BTS.py` in Hierarchical-VT (main branch).
"""
from pathlib import Path

import numpy as np
import polars as pl
import torch
import astropy.units as u
from astropy.coordinates import SkyCoord
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

DATA_DIR = Path("/Users/vedshah/Documents/Research/NU-Miller/Projects/Hierarchical-VT/data/BTS_public")  # TODO: make this portable
SPLIT_FILES = {
    "train": "train_PS_ZTF.parquet",
    "val": "val_PS_ZTF.parquet",
    "test": "test_PS_ZTF.parquet",
}

# ---------------------------------------------------------------------------
# Classes: the seven leaves of the ORACLE BTS taxonomy.
# BTS labels not listed here (bogus, rock, star, TDE, ILRT, ...) form the
# "Anomaly" group, which ORACLE leaves out of training. We drop them too.
# ---------------------------------------------------------------------------
CLASS_MEMBERS = {
    "AGN": ["AGN", "AGN?", "CLAGN", "QSO", "QSO?", "NLS1", "NLSy1?",
            "Blazar", "BL Lac", "blazar", "blazar?", "Seyfert"],
    "CV": ["CV", "CV?", "AM CVn", "Cataclysmic", "nova", "nova-like", "nova?"],
    "Varstar": ["varstar"],
    "SN-Ia": ["SN Ia", "SN Ia-00cx", "SN Ia-03fg", "SN Ia-91T", "SN Ia-91bg",
              "SN Ia-91bg?", "SN Ia-99aa", "SN Ia-CSM", "SN Ia-CSM?",
              "SN Ia-norm", "SN Ia-pec", "SN Ia?", "SN Iax"],
    "SN-II": ["SN II", "SN II-SL", "SN II-norm", "SN II-pec", "SN II?", "SN IIL",
              "SN IIP", "SN IIb", "SN IIb-pec", "SN IIb?", "SN IIn", "SN IIn?",
              "SLSN-II"],
    "SN-Ib/c": ["SN Ib", "SN Ib-pec", "SN Ib/c", "SN Ib/c?", "SN Ib?", "SN Ibn",
                "SN Ibn?", "SN Ic", "SN Ic-BL", "SN Ic-BL?", "SN Ic-SL", "SN Ic?",
                "SN Icn", "SN-Ib/c"],
    "SLSN": ["SLSN-I", "SLSN-I.5", "SLSN-I?"],
}
CLASSES = list(CLASS_MEMBERS)
BTS_TO_CLASS = {bts: name for name, members in CLASS_MEMBERS.items() for bts in members}

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
FLAG = -9.0                                     # stands in for missing values
BAND_WAVELENGTH = {1: 0.476, 2: 0.6215, 3: 0.7545}  # ZTF g, r, i mean wavelength (µm)

STATIC_FEATURES = ["l", "b", "W1mag", "W2mag", "W3mag", "W4mag",
                   "W1_minus_W3", "W2_minus_W3"]
ALERT_FEATURES = ["sky", "sgscore1", "sgscore2", "distpsnr1", "distpsnr2", "fwhm",
                  "diffmaglim", "ndethist", "nmtchps", "drb", "ncovhist", "chinr",
                  "sharpnr", "scorr", "sgmag1", "srmag1", "simag1", "szmag1",
                  "sgmag2", "srmag2", "simag2", "szmag2"]
IMAGE_COLUMNS = ["g_reference", "r_reference", "i_reference"]
IMAGE_SIZE = 63

N_LIGHT_CURVE_FEATURES = 5
N_CONTEXT_FEATURES = len(STATIC_FEATURES) + len(ALERT_FEATURES)
N_CLASSES = len(CLASSES)

# Only these columns are read. The parquet files also carry large Pan-STARRS
# cutouts ("ps") that we never use, so skipping them keeps loading fast.
_COLUMNS = (["ZTFID", "bts_class", "ra", "dec", "jd", "fid", "magpsf", "sigmapsf",
             "W1mag", "W2mag", "W3mag", "W4mag"] + ALERT_FEATURES + IMAGE_COLUMNS)


class BTSDataset(Dataset):
    """BTS sources with a light curve, context features and reference images.

    Args:
        split: "train", "val" or "test" (the exercise uses only "train" and "test").
        augment: Training mode. Each draw cuts the light curve at a random
            2**U(0, 11) days after the first detection, jitters the magnitudes
            by their errors, and randomly rotates and flips the image.
        days: Without augmentation, keep only detections within this many days
            of the first one (None keeps the whole light curve). Change it
            between evaluations with `dataset.days = 16`.
        max_per_class: Keep at most this many sources per class.
        data_dir: Folder holding the parquet files.
    """

    def __init__(self, split, augment=False, days=None, max_per_class=None, data_dir=DATA_DIR):
        self.augment = augment
        self.days = days

        df = pl.read_parquet(Path(data_dir) / SPLIT_FILES[split], columns=_COLUMNS)
        df = df.filter(pl.col("bts_class").is_in(list(BTS_TO_CLASS)))
        df = df.with_columns(pl.Series("class", [BTS_TO_CLASS[c] for c in df["bts_class"]]))
        if max_per_class is not None:
            df = df.filter(pl.int_range(pl.len()).over("class") < max_per_class)

        sky = SkyCoord(ra=df["ra"].list.first().to_numpy() * u.deg,
                       dec=df["dec"].list.first().to_numpy() * u.deg).galactic
        self.df = df.with_columns(
            l=pl.Series(sky.l.deg),
            b=pl.Series(sky.b.deg),
            W1_minus_W3=pl.col("W1mag") - pl.col("W3mag"),
            W2_minus_W3=pl.col("W2mag") - pl.col("W3mag"),
        )
        self.labels = np.array([CLASSES.index(c) for c in self.df["class"]])

    def __len__(self):
        return len(self.labels)

    def class_counts(self):
        return dict(zip(CLASSES, np.bincount(self.labels, minlength=N_CLASSES).tolist()))

    def __getitem__(self, i):
        row = self.df.row(i, named=True)

        # Light curve, time-ordered, with time measured from the first detection
        order = np.argsort(row["jd"])
        jd = np.asarray(row["jd"])[order]
        fid = np.asarray(row["fid"])[order]
        ts = np.stack([
            jd - jd[0],
            np.asarray(row["magpsf"])[order],
            np.asarray(row["sigmapsf"])[order],
            np.vectorize(BAND_WAVELENGTH.get)(fid),
            np.ones_like(jd),                    # photflag: every row is a detection
        ], axis=1).astype(np.float32)
        alerts = np.array([row[f] for f in ALERT_FEATURES], dtype=np.float32).T[order]

        image = np.stack([
            np.zeros((IMAGE_SIZE, IMAGE_SIZE)) if row[c] is None
            else np.reshape(row[c], (IMAGE_SIZE, IMAGE_SIZE))
            for c in IMAGE_COLUMNS
        ]).astype(np.float32)

        # Pretend we are looking at the source partway through its evolution
        if self.augment:
            days = 2 ** np.random.uniform(0, 11)
            ts[:, 1] += np.random.normal(0, ts[:, 2])
            ts[:, 2] += np.random.normal(0, 0.01, len(ts))
            image = _random_rotate_flip(image)
        else:
            days = self.days
        if days is not None:
            keep = ts[:, 0] <= days
            ts, alerts, fid = ts[keep], alerts[keep], fid[keep]

        # Show only the reference image in the band of the latest alert
        image[np.arange(3) != fid[-1] - 1] = 0.0

        # Context: static features plus metadata from the latest alert
        context = np.concatenate([
            np.array([row[f] for f in STATIC_FEATURES], dtype=np.float32),
            alerts[-1],
        ])
        context[np.isnan(context) | (context == -999)] = FLAG

        return {
            "light_curve": torch.from_numpy(ts),
            "context": torch.from_numpy(context),
            "image": torch.from_numpy(image),
            "label": int(self.labels[i]),
            "id": row["ZTFID"],
        }


def _random_rotate_flip(image):
    image = np.rot90(image, k=np.random.randint(4), axes=(1, 2))
    if np.random.rand() < 0.5:
        image = np.flip(image, axis=2)
    if np.random.rand() < 0.5:
        image = np.flip(image, axis=1)
    return np.ascontiguousarray(image)


def collate(batch):
    """Stack samples into a batch, padding light curves to the longest one."""
    return {
        "light_curve": pad_sequence([s["light_curve"] for s in batch], batch_first=True, padding_value=FLAG),
        "length": torch.tensor([len(s["light_curve"]) for s in batch]),
        "context": torch.stack([s["context"] for s in batch]),
        "image": torch.stack([s["image"] for s in batch]),
        "label": torch.tensor([s["label"] for s in batch]),
        "id": [s["id"] for s in batch],
    }


if __name__ == "__main__":
    dataset = BTSDataset("val", augment=True)
    print(len(dataset), "sources:", dataset.class_counts())
    batch = collate([dataset[i] for i in range(8)])
    for key, value in batch.items():
        print(f"{key:7s}", tuple(value.shape) if torch.is_tensor(value) else value[:3])
