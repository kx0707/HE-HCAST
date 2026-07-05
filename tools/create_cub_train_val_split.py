#!/usr/bin/env python3
import argparse
import json
import os
import random
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description='Create CUB train/val/test split for val-FPA selection.')
    parser.add_argument('--src-root', required=True, type=Path)
    parser.add_argument('--dst-root', required=True, type=Path)
    parser.add_argument('--val-ratio', default=0.1, type=float)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--link-mode', default='symlink', choices=['symlink', 'hardlink', 'copy'])
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def list_files(class_dir):
    return sorted(p for p in class_dir.iterdir() if p.is_file())


def ensure_clean_dst(dst_root, overwrite):
    if not dst_root.exists():
        return
    existing = list(dst_root.iterdir())
    if existing and not overwrite:
        raise FileExistsError(f'{dst_root} already exists and is not empty. Use --overwrite to rebuild it.')
    if overwrite:
        shutil.rmtree(dst_root)


def link_or_copy(src, dst, mode):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == 'symlink':
        try:
            os.symlink(src, dst)
            return 'symlink'
        except OSError:
            mode = 'hardlink'
    if mode == 'hardlink':
        try:
            os.link(src, dst)
            return 'hardlink'
        except OSError:
            mode = 'copy'
    shutil.copy2(src, dst)
    return 'copy'


def split_class(files, val_ratio, rng):
    files = list(files)
    rng.shuffle(files)
    if len(files) < 2:
        raise ValueError('Each class needs at least two images to keep samples in both train and val.')
    n_val = int(round(len(files) * val_ratio))
    n_val = max(1, min(n_val, len(files) - 1))
    val_files = sorted(files[:n_val])
    train_files = sorted(files[n_val:])
    return train_files, val_files


def materialize(files, dst_dir, mode):
    used_modes = {}
    for src in files:
        actual_mode = link_or_copy(src, dst_dir / src.name, mode)
        used_modes[actual_mode] = used_modes.get(actual_mode, 0) + 1
    return used_modes


def merge_counts(total, counts):
    for key, value in counts.items():
        total[key] = total.get(key, 0) + value


def main():
    args = parse_args()
    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError('--val-ratio must be between 0 and 1.')

    source_train = args.src_root / 'train'
    source_test = args.src_root / 'test'
    if not source_train.is_dir() or not source_test.is_dir():
        raise FileNotFoundError('Expected train and test directories under --src-root.')

    ensure_clean_dst(args.dst_root, args.overwrite)
    rng = random.Random(args.seed)

    train_classes = sorted(p for p in source_train.iterdir() if p.is_dir())
    test_classes = sorted(p for p in source_test.iterdir() if p.is_dir())
    train_names = [p.name for p in train_classes]
    test_names = [p.name for p in test_classes]
    if train_names != test_names:
        raise ValueError('Train and test class directories do not match exactly.')

    manifest = {
        'source_train': str(source_train),
        'source_test': str(source_test),
        'output_root': str(args.dst_root),
        'split_ratio': {'train': 1.0 - args.val_ratio, 'val': args.val_ratio},
        'seed': args.seed,
        'classes': {},
        'totals': {'train': 0, 'val': 0, 'test': 0},
        'link_mode_requested': args.link_mode,
        'link_mode_used': {},
    }

    for class_dir in train_classes:
        class_name = class_dir.name
        train_files, val_files = split_class(list_files(class_dir), args.val_ratio, rng)
        test_files = list_files(source_test / class_name)

        merge_counts(manifest['link_mode_used'], materialize(train_files, args.dst_root / 'train' / class_name, args.link_mode))
        merge_counts(manifest['link_mode_used'], materialize(val_files, args.dst_root / 'val' / class_name, args.link_mode))
        merge_counts(manifest['link_mode_used'], materialize(test_files, args.dst_root / 'test' / class_name, args.link_mode))

        counts = {'train': len(train_files), 'val': len(val_files), 'test': len(test_files)}
        manifest['classes'][class_name] = counts
        for split, count in counts.items():
            manifest['totals'][split] += count

    manifest_path = args.dst_root / 'split_manifest.json'
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open('w') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write('\n')

    print(json.dumps(manifest['totals'], sort_keys=True))
    print(f'Wrote {manifest_path}')


if __name__ == '__main__':
    main()
