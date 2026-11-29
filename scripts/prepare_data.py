"""Prepare local MIND archives or raw Adressa-1week for the shared GLORY runner."""
import argparse
import bisect
import hashlib
import json
import random
import shutil
import tarfile
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone, timedelta
from pathlib import Path
from itertools import groupby


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_mind(train_zip, dev_zip, output):
    # Extract only known plain data members, never arbitrary archive paths/pickles.
    archives = {'train': zipfile.ZipFile(train_zip), 'val': zipfile.ZipFile(dev_zip)}
    with ExitStack() as stack:
        for archive in archives.values():
            stack.enter_context(archive)
            for name in ('news.tsv', 'behaviors.tsv', 'entity_embedding.vec'):
                archive.getinfo(name)
        output.mkdir(parents=True, exist_ok=False)
        for split, archive in archives.items():
            (output / split).mkdir()
            for name in ('news.tsv', 'behaviors.tsv', 'entity_embedding.vec'):
                with archive.open(name) as source, (output / split / name).open('wb') as dest:
                    shutil.copyfileobj(source, dest)
        # Upstream preprocessing expects test metadata; this is NOT a held-out test.
        shutil.copytree(output / 'val', output / 'test')
    metadata = {'dataset': 'MIND-small', 'test_is_validation_copy': True,
                'train_zip_sha256': sha256(train_zip), 'dev_zip_sha256': sha256(dev_zip)}
    (output / 'preparation.json').write_text(json.dumps(metadata, indent=2) + '\n')


def read_adressa(archive_path):
    events, titles, title_times = [], {}, {}
    stats = Counter()
    days = set()
    with tarfile.open(archive_path, 'r|gz') as archive:
        for member in archive:
            if not member.isfile() or not Path(member.name).name.startswith('201701'):
                continue
            days.add(Path(member.name).name)
            print(f'Reading {member.name}', flush=True)
            stream = archive.extractfile(member)
            for raw in stream:
                stats['raw_events'] += 1
                row = json.loads(raw)
                # URL-only records include non-article page views; require article ID/title.
                if not all(row.get(key) for key in ('userId', 'id', 'title', 'time')):
                    stats['missing_article_fields'] += 1
                    continue
                title = row['title']
                if isinstance(title, list):
                    title = ' '.join(str(part) for part in title)
                if not isinstance(title, str) or not title.strip():
                    stats['empty_title'] += 1
                    continue
                timestamp = int(row['time'])
                item, user = str(row['id']), str(row['userId'])
                events.append((user, item, timestamp))
                if item not in title_times or timestamp < title_times[item]:
                    title_times[item] = timestamp
                    titles[item] = ' '.join(title.split())
    if days != {f'201701{day:02d}' for day in range(1, 8)}:
        raise ValueError(f'Expected all seven Adressa day files, found {sorted(days)}')
    return events, titles, dict(stats)


class _PopularityStrata:
    """Articles bucketed by click count on a log2 scale, updated as the week progresses.

    A click is the only thing that makes an article visible, so every bucketed article was
    necessarily first seen before the current timestamp.

    MEASURED LIMITATION. Matching on cumulative prior clicks only partly removes the free
    popularity signal. Against train-split readership -- the statistic Head and the graph
    audit use -- popularity-only AUC goes 0.9924 -> 0.9278 on day 5 and 0.6969 -> 0.3208 on
    day 6, so day 6 inverts rather than equalising. Two causes, measured separately:

    1. A log2 bucket spans a factor of two. The positive is chosen by having been clicked,
       so inside its bucket it sits systematically high, while negatives are drawn evenly
       across the band.
    2. Article age is confounded with cumulative clicks. Bucket 1 holds both a brand-new
       day-6 article and an old article nobody read. Many day-6 positives have zero
       train-split readership while their matched negatives have some, which flips the sign.

    Proportional-to-clicks draws score 0.5594 on day 5 but 0.2839 on day 6, so neither
    variant is sufficient on its own. Matching on click *rate* or stratifying on article age
    would address cause 2; narrower bands would address cause 1. Until then, treat this mode
    as a partial control and read `matching_quality` alongside these numbers -- a small
    mean bucket distance does NOT imply the free signal is gone.
    """

    def __init__(self, size):
        self.clicks = [0] * size
        self.bucket = [None] * size
        self.slot = [None] * size
        self.members = defaultdict(list)

    def count(self, index):
        return self.clicks[index]

    def add_click(self, index):
        previous = self.bucket[index]
        self.clicks[index] += 1
        current = self.clicks[index].bit_length()
        if previous == current:
            return
        if previous is not None:
            members = self.members[previous]
            at = self.slot[index]
            moved = members.pop()
            if at != len(members):
                members[at] = moved
                self.slot[moved] = at
        members = self.members[current]
        self.slot[index] = len(members)
        members.append(index)
        self.bucket[index] = current

    def widening(self, target):
        """Bucket ids ordered by distance from `target`, nearer and then lower first."""
        present = sorted(b for b, members in self.members.items() if members)
        return sorted(present, key=lambda b: (abs(b - target), b))


def _emit_popularity(files, by_user, user_numbers, available, times, ids, tz,
                     rng, negatives, counts, skipped):
    """Draw negatives whose popularity matches the positive's, both counted before the impression.

    Uniform negatives leave popularity a free discriminator: on Adressa-1week the clicked
    article is Head (top-20% by distinct readers) 98.80% of the time against a 13.84% Head
    candidate list, and ranking by raw training popularity alone already scores 0.9924 AUC
    on day 5. Nothing is left for the news graph to explain, which is why a neighbour
    scoring change cannot show up in the metrics.

    Each negative is therefore drawn from the positive's own popularity bucket -- click
    counts on a log2 scale -- widening to neighbouring buckets only when a bucket cannot
    supply enough distinct articles. _PopularityStrata documents how much of the free signal
    this actually removes; it is a partial control, not a solved one.

    Popularity is recounted as the week progresses and never includes the impression's own
    timestamp, so no future click can influence a candidate list. This walks every click in
    global time order, which is why impressions come out time-ordered here rather than
    grouped by user; `preparation.json` records which order was used.
    """
    timeline = sorted((timestamp, user, item)
                      for user, events in by_user.items() for timestamp, item in events)
    position = {item: index for index, item in enumerate(available)}
    strata = _PopularityStrata(len(available))
    history = defaultdict(list)
    quality = Counter()

    for timestamp, group in groupby(timeline, key=lambda row: row[0]):
        # Materialise the group: clicks sharing a timestamp must not inform each other,
        # neither through history nor through popularity.
        current = [(user, item) for _, user, item in group]
        day = datetime.fromtimestamp(timestamp, tz).day
        if day >= 5:
            split = {5: 'train', 6: 'val', 7: 'test'}[day]
            end = bisect.bisect_left(times, timestamp)
            for user, item in current:
                past = history[user]
                excluded = set(past) | {item}
                chosen = set()
                limit = min(negatives, end)
                # A positive seen for the first time right now has zero prior clicks, so it
                # matches the least-read bucket -- exactly the fresh articles day 6 and 7 are
                # full of.
                target = strata.count(position[item]).bit_length()
                for candidate_bucket in strata.widening(target):
                    if len(chosen) >= limit:
                        break
                    members = strata.members[candidate_bucket]
                    for _ in range(max(50, limit * 10)):
                        if len(chosen) >= limit:
                            break
                        candidate = available[members[rng.randrange(len(members))]]
                        if candidate not in excluded:
                            chosen.add(candidate)
                            quality['bucket_distance'] += abs(candidate_bucket - target)
                quality['negatives'] += len(chosen)
                quality['short_candidate_lists'] += len(chosen) < limit
                if chosen and past:
                    candidates = [f'{ids[item]}-1'] + [f'{ids[n]}-0' for n in sorted(chosen)]
                    rng.shuffle(candidates)
                    counts[split] += 1
                    row = [f'{split}-{counts[split]}', f'U{user_numbers[user]}', str(timestamp),
                           ' '.join(ids[n] for n in past), ' '.join(candidates)]
                    files[split].write('\t'.join(row) + '\n')
                else:
                    skipped[split] += 1
        # Only now does this timestamp become part of the past.
        for user, item in current:
            history[user].append(item)
            strata.add_click(position[item])
    drawn = quality['negatives']
    return {'negatives_drawn': drawn,
            'mean_bucket_distance': round(quality['bucket_distance'] / drawn, 4) if drawn else None,
            'impressions_with_fewer_negatives_than_requested': quality['short_candidate_lists']}


def write_adressa(events, titles, output, seed=3407, negatives=20, negative_sampling='uniform'):
    if negatives < 1:
        raise ValueError('negatives must be positive')
    if negative_sampling not in ('uniform', 'popularity'):
        raise ValueError("negative_sampling must be 'uniform' or 'popularity'")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Refusing to replace existing data: {output}')
    # Source files use Norwegian local dates (CET, UTC+1 in January 2017).
    tz = timezone(timedelta(hours=1))
    by_user, first_seen = defaultdict(list), {}
    duplicate_count = len(events) - len(set(events))
    for user, item, timestamp in sorted(set(events), key=lambda row: (row[2], row[0], row[1])):
        day = datetime.fromtimestamp(timestamp, tz).strftime('%Y%m%d')
        if not '20170101' <= day <= '20170107':
            continue
        by_user[user].append((timestamp, item))
        first_seen[item] = min(first_seen.get(item, timestamp), timestamp)
    ids = {item: f'N{i + 1}' for i, item in enumerate(sorted(first_seen))}
    available = sorted(first_seen, key=lambda item: (first_seen[item], item))
    times = [first_seen[item] for item in available]
    rng = random.Random(seed)
    counts, skipped = Counter(), Counter()
    output.mkdir(parents=True)
    with ExitStack() as stack:
        files = {}
        for split, last_day in [('train', '20170105'), ('val', '20170106'), ('test', '20170107')]:
            folder = output / split
            folder.mkdir()
            files[split] = stack.enter_context((folder / 'behaviors.tsv').open('w'))
            with (folder / 'news.tsv').open('w') as news:
                for item in sorted(ids):
                    if datetime.fromtimestamp(first_seen[item], tz).strftime('%Y%m%d') <= last_day:
                        news.write('\t'.join([ids[item], 'news', 'news', titles[item], '', '', '[]', '[]']) + '\n')
            (folder / 'entity_embedding.vec').write_text('')
        if negative_sampling == 'popularity':
            user_numbers = {user: number for number, user in enumerate(sorted(by_user), 1)}
            matching = _emit_popularity(files, by_user, user_numbers, available, times,
                                        ids, tz, rng, negatives, counts, skipped)
            row_order = 'global-time-order'
        else:
            matching, row_order = None, 'user-then-time-order'
            _emit_uniform(files, by_user, available, times, ids, tz, rng,
                          negatives, counts, skipped)
    metadata = {'dataset': 'Adressa-1week', 'protocol': 'project-cet-days1-4-history-day5-train-day6-val-day7-test',
                'candidate_seed': seed, 'sampled_negatives': negatives,
                'negative_sampling': negative_sampling, 'row_order': row_order,
                'test_is_validation_copy': False, 'impressions': dict(counts),
                'skipped_empty_history_or_pool': dict(skipped), 'duplicate_events_removed': duplicate_count,
                'articles': len(ids), 'users': len(by_user)}
    if negative_sampling == 'popularity':
        metadata.update({
            'negative_matching': 'each negative drawn from the positive\'s log2 click-count '
                                 'bucket, counting only clicks strictly before the impression',
            'matching_quality': matching,
        })
    (output / 'preparation.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata


def _emit_uniform(files, by_user, available, times, ids, tz, rng, negatives, counts, skipped):
    """Upstream behaviour, kept byte-identical: uniform draws over articles seen earlier."""
    for user_index, user in enumerate(sorted(by_user), 1):
        history = []
        for timestamp, simultaneous in groupby(by_user[user], key=lambda event: event[0]):
            items = [event[1] for event in simultaneous]
            for item in items:
                day = datetime.fromtimestamp(timestamp, tz).day
                if day >= 5:
                    split = {5: 'train', 6: 'val', 7: 'test'}[day]
                    excluded = set(history) | {item}
                    end = bisect.bisect_left(times, timestamp)
                    # Uniform sampling from prior available articles, without future-click exclusion.
                    chosen = set()
                    limit = min(negatives, end)
                    for _ in range(max(100, limit * 20)):
                        if len(chosen) == limit or not end:
                            break
                        candidate = available[rng.randrange(end)]
                        if candidate not in excluded:
                            chosen.add(candidate)
                    if len(chosen) < limit:
                        pool = [n for n in available[:end] if n not in excluded and n not in chosen]
                        chosen.update(rng.sample(pool, min(limit - len(chosen), len(pool))))
                    if chosen and history:
                        candidates = [f'{ids[item]}-1'] + [f'{ids[n]}-0' for n in sorted(chosen)]
                        rng.shuffle(candidates)
                        counts[split] += 1
                        row = [f'{split}-{counts[split]}', f'U{user_index}', str(timestamp),
                               ' '.join(ids[n] for n in history), ' '.join(candidates)]
                        files[split].write('\t'.join(row) + '\n')
                    else:
                        skipped[split] += 1
            history.extend(items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='dataset', required=True)
    mind = sub.add_parser('mind-small')
    mind.add_argument('--train-zip', type=Path, required=True)
    mind.add_argument('--dev-zip', type=Path, required=True)
    mind.add_argument('--output', type=Path, default=Path('data/MINDsmall'))
    adressa = sub.add_parser('adressa-1week')
    adressa.add_argument('--archive', type=Path, required=True)
    adressa.add_argument('--output', type=Path, default=Path('data/AdressaSmall'))
    adressa.add_argument('--seed', type=int, default=3407)
    adressa.add_argument('--negatives', type=int, default=20)
    adressa.add_argument('--negative-sampling', choices=['uniform', 'popularity'], default='uniform',
                         help='uniform (declared protocol) draws negatives evenly from articles '
                              'seen earlier, which leaves popularity a free discriminator: the '
                              'positive is Head 98.80%% of the time against a 13.84%% Head '
                              'candidate list. popularity weights each draw by the clicks the '
                              'article had before the impression, lifting candidates to about '
                              '99.28%% Head so accuracy can no longer come from popularity alone. '
                              'It changes the evaluation protocol, so results are comparable only '
                              'against arms prepared the same way, not against published numbers.')
    args = parser.parse_args()
    if args.dataset == 'mind-small':
        prepare_mind(args.train_zip, args.dev_zip, args.output)
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        events, titles, stats = read_adressa(args.archive)
        info = write_adressa(events, titles, args.output, args.seed, args.negatives,
                             args.negative_sampling)
        info.update(source_sha256=sha256(args.archive), raw_filter_counts=stats)
        (args.output / 'preparation.json').write_text(json.dumps(info, indent=2) + '\n')
    print(f'Prepared {args.output}; see preparation.json')


if __name__ == '__main__':
    main()
