import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import pysam
import pyBigWig

_LUT_ONEHOT = np.zeros((256, 4), dtype=np.float32)
for base, vec in [('A', [1, 0, 0, 0]), ('C', [0, 1, 0, 0]), ('G', [0, 0, 1, 0]), ('T', [0, 0, 0, 1])]:
    _LUT_ONEHOT[ord(base)] = vec
    _LUT_ONEHOT[ord(base.lower())] = vec

_LUT_VALID = np.zeros(256, dtype=np.float32)
for base in ['A', 'C', 'G', 'T', 'a', 'c', 'g', 't']:
    _LUT_VALID[ord(base)] = 1.0


def one_hot_encode(seq):
    seq_bytes = np.frombuffer(seq.encode('ascii'), dtype=np.uint8)
    return _LUT_ONEHOT[seq_bytes].T


def get_sequence_validity_mask(seq):
    seq_bytes = np.frombuffer(seq.encode('ascii'), dtype=np.uint8)
    return _LUT_VALID[seq_bytes]


def apply_reverse_complement_batch(X_batch):
    X_flipped = torch.flip(X_batch, dims=[2])
    return X_flipped[:, [3, 2, 1, 0], :]


def load_scale_factor(path="data/scale_factor.json", default=1.0):
    if not os.path.exists(path):
        print(f"[AVISO] {path} não encontrado. Usando scale_factor={default}. Execute gerar_janelas.py primeiro.")
        return default
    with open(path) as f:
        info = json.load(f)
    print(f"[INFO] scale_factor carregado de {path}: {info['scale_factor']:.4f} (método: {info.get('method', 'desconhecido')})")
    return info["scale_factor"]


class GenomicDataset(Dataset):
  
    def __init__(self, fasta_path, bigwig_path, coordinates_list, scale_factor=1.0, window_size=10000):
        self.default_fasta = fasta_path
        self.default_bw = bigwig_path
        self.coordinates = coordinates_list
        self.scale_factor = scale_factor
        self.window_size = window_size
        self._fasta_handles = {}
        self._bw_handles = {}

    def __len__(self):
        return len(self.coordinates)

    def _get_handles(self, fasta_file, bw_file):
        if fasta_file not in self._fasta_handles:
            self._fasta_handles[fasta_file] = pysam.FastaFile(fasta_file)
        if bw_file not in self._bw_handles:
            self._bw_handles[bw_file] = pyBigWig.open(bw_file)
        return self._fasta_handles[fasta_file], self._bw_handles[bw_file]

    def __getitem__(self, idx):
        row = self.coordinates[idx]
        chrom, orig_start, orig_end = row[0], int(row[1]), int(row[2])
        fasta_file = row[3] if len(row) > 3 and pd.notna(row[3]) else self.default_fasta
        bw_file = row[4] if len(row) > 4 and pd.notna(row[4]) else self.default_bw

        fasta_handle, bw_handle = self._get_handles(fasta_file, bw_file)

        if self.window_size is not None:
            mid = (orig_start + orig_end) // 2
            start = max(0, mid - self.window_size // 2)
            end = start + self.window_size
        else:
            start, end = orig_start, orig_end

        target_len = end - start
        seq = fasta_handle.fetch(chrom, start, end)
        seq_onehot = one_hot_encode(seq)
        seq_mask = get_sequence_validity_mask(seq)

        raw_signal = bw_handle.values(chrom, start, end)
        cov_mask = np.array(
            [0.0 if (v is None or np.isnan(v)) else 1.0 for v in raw_signal],
            dtype=np.float32
        )
        signal = np.array(
            [0.0 if (v is None or np.isnan(v)) else v for v in raw_signal],
            dtype=np.float32
        ) / self.scale_factor

        y_mask_raw = seq_mask * cov_mask

        cur_len = seq_onehot.shape[1]
        if cur_len < target_len:
            pad_len = target_len - cur_len
            X = np.pad(seq_onehot, ((0, 0), (0, pad_len)), mode='constant')
            y = np.pad(signal, (0, pad_len), mode='constant')
            y_mask = np.pad(y_mask_raw, (0, pad_len), mode='constant')
        else:
            X = seq_onehot[:, :target_len]
            y = signal[:target_len]
            y_mask = y_mask_raw[:target_len]

        return (
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(y_mask, dtype=torch.float32),
        )
