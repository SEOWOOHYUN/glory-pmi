"""Write a prepared dataset with a smaller validation split, for cheaper model selection.

Adressa-1week validation holds 253,444 impressions against MIND-small's 70,938, and
validation runs one impression at a time, so it dominates the cost of a run. Sampling
whole users keeps the paired user-level bootstrap valid and barely costs any power: at
50,000 impressions the AUC interval is about +/-0.0011, far inside a 1-2% target.

Training and test are copied unchanged. The result is one self-consistent directory with
one data fingerprint, so the SAME reduced validation is used for model selection and for
the final paired comparison -- checkpoint_signature covers every split, so a checkpoint
trained here cannot be re-scored against the unreduced directory.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

NAMES = ('news.tsv', 'behaviors.tsv', 'entity_embedding.vec')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def link_or_copy(source, destination):
    """Hard-link to avoid a second copy of a 100 MB TSV; fall back across filesystems."""
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def read_users(path):
    """Impression rows per user, keeping only rows the runner would count (nonempty history)."""
    by_user = defaultdict(list)
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) != 5:
                raise ValueError(f'Expected five behavior fields: {path}')
            if fields[3].strip():
                by_user[fields[1]].append(line)
    return by_user


def select_users(by_user, target, seed):
    """Add whole users in a seeded order until the impression target is reached."""
    users = sorted(by_user)
    random.Random(seed).shuffle(users)
    chosen, total = [], 0
    for user in users:
        if total >= target:
            break
        chosen.append(user)
        total += len(by_user[user])
    return set(chosen), total


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, required=True, help='prepared dataset directory')
    parser.add_argument('--output', type=Path, required=True, help='new directory to write')
    parser.add_argument('--val-impressions', type=int, default=50000,
                        help='approximate target; whole users are kept (default: 50000)')
    parser.add_argument('--seed', type=int, default=3407, help='user sampling seed')
    args = parser.parse_args()

    if args.val_impressions < 1:
        raise ValueError('--val-impressions must be positive')
    if args.output.exists():
        raise FileExistsError(f'Refusing to replace existing data: {args.output}')

    for split in ('train', 'val', 'test'):
        for name in NAMES:
            if not (args.input / split / name).is_file():
                raise FileNotFoundError(args.input / split / name)

    by_user = read_users(args.input / 'val/behaviors.tsv')
    original = sum(len(rows) for rows in by_user.values())
    if args.val_impressions >= original:
        raise ValueError(f'--val-impressions {args.val_impressions} does not reduce '
                         f'{original} usable validation impressions')
    keep, kept = select_users(by_user, args.val_impressions, args.seed)

    args.output.mkdir(parents=True)
    for split in ('train', 'val', 'test'):
        (args.output / split).mkdir()
        for name in NAMES:
            source, destination = args.input / split / name, args.output / split / name
            if split == 'val' and name == 'behaviors.tsv':
                continue
            link_or_copy(source, destination)

    # Preserve the original row order so candidate order and tie-breaking are unchanged.
    with (args.output / 'val/behaviors.tsv').open('w', encoding='utf-8') as out:
        with (args.input / 'val/behaviors.tsv').open(encoding='utf-8') as stream:
            for line in stream:
                fields = line.rstrip('\r\n').split('\t')
                if fields[3].strip() and fields[1] in keep:
                    out.write(line)

    source_meta = args.input / 'preparation.json'
    metadata = json.loads(source_meta.read_text()) if source_meta.is_file() else {}
    metadata.update({
        'reduced_from': str(args.input.resolve()),
        'reduced_split': 'val',
        'val_user_sample_seed': args.seed,
        'val_users_kept': len(keep),
        'val_users_total': len(by_user),
        'val_impressions_kept': kept,
        'val_impressions_original_usable': original,
        'val_impressions_target': args.val_impressions,
        'train_and_test_unchanged': True,
        'source_val_behaviors_sha256': sha256(args.input / 'val/behaviors.tsv'),
        'scope': 'Cheaper model selection. Use this same directory for selection and for the '
                 'paired comparison; a checkpoint trained here cannot be re-scored against the '
                 'unreduced directory because the data fingerprint differs.',
    })
    (args.output / 'preparation.json').write_text(json.dumps(metadata, indent=2) + '\n')

    print(json.dumps({'output': str(args.output), 'val_users': f'{len(keep)}/{len(by_user)}',
                      'val_impressions': f'{kept}/{original}',
                      'reduction': f'{original / kept:.1f}x'}, indent=2))


if __name__ == '__main__':
    main()
