"""Sample-image figure for the paper: two lesions per class from HAM10000.

    py make_samples.py --images ../ISIC-images --meta ../ham10000_metadata_2026-10-11.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
# Same mapping as the notebook (ISIC_DIAGNOSIS_MAP)
DIAGNOSIS_MAP = {
    'nevus': 'nv',
    'pigmented benign keratosis': 'bkl',
    'melanoma, nos': 'mel',
    'basal cell carcinoma': 'bcc',
    'squamous cell carcinoma, nos': 'akiec',
    'solar or actinic keratosis': 'akiec',
    'dermatofibroma': 'df',
    'benign soft tissue proliferations - vascular': 'vasc',
}
PER_CLASS = 2
TILE_PX = 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', type=Path, required=True)
    ap.add_argument('--meta', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path(__file__).parent / 'figs' / 'samples.pdf')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.meta)
    raw = df['diagnosis_3'].fillna(df['diagnosis_2']).astype(str).str.strip().str.lower()
    df = df.assign(dx=raw.map(DIAGNOSIS_MAP))
    # Counts match the training data (the notebook keeps the one synthetic image); never show it as a sample
    counts = df['dx'].value_counts()
    df = df[df['dx'].notna() & df['image_manipulation'].isna()]

    fig, axes = plt.subplots(PER_CLASS, len(CLASSES), figsize=(3.4, 0.98), gridspec_kw=dict(wspace=0.04, hspace=0.04))
    for j, cls in enumerate(CLASSES):
        # One image per lesion, so the two tiles of a class are different lesions
        picks = (df[df['dx'] == cls].drop_duplicates('lesion_id')
                 .sample(PER_CLASS, random_state=args.seed)['isic_id'])
        for i, isic_id in enumerate(picks):
            path = args.images / f'{isic_id}.jpg'
            if not path.exists():
                raise FileNotFoundError(path)
            img = Image.open(path).convert('RGB')
            s = min(img.size)
            left, top = (img.width - s) // 2, (img.height - s) // 2
            img = img.crop((left, top, left + s, top + s)).resize((TILE_PX, TILE_PX), Image.LANCZOS)
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_axis_off()
            print(f'{cls:6s} {isic_id}')
        axes[0, j].set_title(f'{cls}\n$n$={counts[cls]:,}', fontsize=6, pad=2, linespacing=0.9)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches='tight', pad_inches=0.01, dpi=300)
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
