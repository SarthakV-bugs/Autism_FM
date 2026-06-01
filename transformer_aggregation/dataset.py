import torch
import pandas as pd
from torch.utils.data import Dataset


class VariantDataset(Dataset):
    def __init__(self, samples, label_map):
        """
        Args:
            samples:   list of dicts loaded from .pt file
                       each dict has keys: embeddings, mask, sample_id, num_variants
            label_map: dict {sample_id -> 0/1}
        """
        self.items = []
        skipped = 0

        for s in samples:
            sid = s['sample_id']
            if sid not in label_map:
                skipped += 1
                continue
            self.items.append({
                'embeddings': s['embeddings'],                          # float32 [MAX_LEN, 1280]
                'mask':       s['mask'],                                # bool    [MAX_LEN]
                'label':      torch.tensor(label_map[sid], dtype=torch.long),
                'sample_id':  sid,
            })

        if skipped > 0:
            print(f"[Dataset] Skipped {skipped} samples not found in label map.")

        print(f"[Dataset] Built dataset with {len(self.items)} samples.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_fn(batch):
    return {
        'embeddings': torch.stack([b['embeddings'] for b in batch]),   # [B, MAX_LEN, 1280]
        'mask':       torch.stack([b['mask']       for b in batch]),   # [B, MAX_LEN]
        'label':      torch.stack([b['label']      for b in batch]),   # [B]
        'sample_id':  [b['sample_id']              for b in batch],
    }


def load_label_map(csv_path):
    """
    Read labels CSV and return {subject_sp_id -> 0/1}.
    asd column is TRUE/FALSE strings.
    """
    df = pd.read_csv(csv_path)
    df['label'] = df['asd'].map(lambda x: 1 if str(x).strip().upper() == 'TRUE' else 0)
    label_map = dict(zip(df['subject_sp_id'], df['label']))

    n_asd     = sum(v == 1 for v in label_map.values())
    n_control = sum(v == 0 for v in label_map.values())
    print(f"[Labels] ASD={n_asd}, control={n_control}, total={len(label_map)}")

    return label_map