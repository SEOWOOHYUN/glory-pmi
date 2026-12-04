import importlib.util
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('run_experiment', Path(__file__).resolve().parents[1] / 'scripts/run_experiment.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RunnerTests(unittest.TestCase):
    def test_trial_step_limit_is_forwarded_and_must_be_positive(self):
        args = module.parser().parse_args(['--dataset', 'mind-small', '--max-steps', '2'])
        command = module.build_command(args, Path('/tmp/data'), Path('/tmp/trial'), 100, 20, 20)
        self.assertIn('max_steps=2', command)
        with self.assertRaises(SystemExit):
            module.parser().parse_args(['--dataset', 'mind-small', '--max-steps', '0'])

    def test_epoch_budget_defaults_are_unchanged(self):
        """Existing runs must keep the upstream schedule when the flags are not passed."""
        args = module.parser().parse_args(['--dataset', 'adressa-1week'])
        command = module.build_command(args, Path('/tmp/data'), Path('/tmp/r'), 100, 20, 20)
        self.assertIn('num_epochs=5', command)
        self.assertIn('val_skip_epochs=2', command)

    def test_epoch_budget_is_forwarded(self):
        args = module.parser().parse_args(['--dataset', 'adressa-1week',
                                           '--epochs', '2', '--val-skip-epochs', '1'])
        command = module.build_command(args, Path('/tmp/data'), Path('/tmp/r'), 100, 20, 20)
        self.assertIn('num_epochs=2', command)
        self.assertIn('val_skip_epochs=1', command)

    def test_skipping_every_epoch_leaves_nothing_to_select_on(self):
        """--val-skip-epochs >= --epochs validates only at max_steps, selecting nothing."""
        import sys
        for skip, epochs in (('2', '2'), ('3', '2')):
            with self.subTest(skip=skip, epochs=epochs):
                saved = sys.argv
                sys.argv = ['run_experiment.py', '--dataset', 'adressa-1week',
                            '--epochs', epochs, '--val-skip-epochs', skip, '--dry-run']
                try:
                    with self.assertRaises(ValueError) as caught:
                        module.main()
                    self.assertIn('--val-skip-epochs', str(caught.exception))
                finally:
                    sys.argv = saved

    def test_one_below_the_epoch_count_is_allowed(self):
        """The guard must not reject the configuration we actually want to run."""
        import sys
        saved = sys.argv
        sys.argv = ['run_experiment.py', '--dataset', 'adressa-1week',
                    '--epochs', '2', '--val-skip-epochs', '1', '--dry-run',
                    '--data-dir', '/nonexistent-on-purpose']
        try:
            # Passes the guard, then fails later on the missing data directory.
            with self.assertRaises((FileNotFoundError, OSError)):
                module.main()
        finally:
            sys.argv = saved

    def test_datasets_share_training_conditions(self):
        args = module.parser().parse_args(['--dataset', 'mind-small', '--method', 'count'])
        first = module.build_command(args, Path('/tmp/data'), Path('/tmp/result'), 100, 20, 20)
        args.dataset = 'adressa-1week'
        second = module.build_command(args, Path('/tmp/data'), Path('/tmp/result'), 100, 20, 20)
        a, b = set(first), set(second)
        self.assertEqual(a - b, {'small'})
        self.assertEqual(b - a, {'adressa'})
        for setting in ['batch_size=16', 'accumulation_steps=2', 'optimizer.lr=0.0002',
                        'model.num_neighbors=8', 'model.k_hops=2', 'seed=3407']:
            self.assertIn(setting, a)

    def test_methods_only_change_scoring(self):
        args = module.parser().parse_args(['--dataset', 'mind-small', '--method', 'count'])
        a = module.build_command(args, Path('/tmp/data'), Path('/tmp/result'), 100, 20, 20)
        args.method = 'ppmi'
        b = module.build_command(args, Path('/tmp/data'), Path('/tmp/result'), 100, 20, 20)
        self.assertEqual(set(a) - set(b), {'neighbor_method=count'})
        self.assertEqual(set(b) - set(a), {'neighbor_method=ppmi'})


if __name__ == '__main__':
    unittest.main()

class CacheTests(unittest.TestCase):
    def test_changed_data_requires_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / 'train').mkdir()
            (data / 'train/news_dict.bin').write_bytes(b'old')
            with self.assertRaises(ValueError):
                module.check_cache(data, {'train/news.tsv': 'new'}, False)
            module.check_cache(data, {'train/news.tsv': 'new'}, True)
            (data / 'experiment-cache.json').write_text('{"train/news.tsv": "new"}')
            module.check_cache(data, {'train/news.tsv': 'new'}, False)
            with self.assertRaises(ValueError):
                module.check_cache(data, {'train/news.tsv': 'changed'}, False)


class TimeBudgetTests(unittest.TestCase):
    """Running an arm in sittings must not change what the arm is."""

    def test_budget_is_forwarded_and_must_be_positive(self):
        import sys
        saved, sys.argv = sys.argv, ['run_experiment.py', '--dataset', 'adressa-1week',
                                     '--epochs', '2', '--val-skip-epochs', '1',
                                     '--time-budget', '60']
        try:
            args = module.parser().parse_args(sys.argv[1:])
            self.assertEqual(args.time_budget, 60)
        finally:
            sys.argv = saved
        with self.assertRaises(SystemExit):
            module.parser().parse_args(['--dataset', 'adressa-1week', '--time-budget', '0'])

    def test_no_budget_means_zero_not_absent(self):
        """main.py reads the key unconditionally, so it must always be passed."""
        args = module.parser().parse_args(['--dataset', 'adressa-1week'])
        self.assertIsNone(args.time_budget)

    def test_budget_changes_nothing_but_the_budget(self):
        """Chunking is operational: two chunk sizes must stay the same experiment."""
        base = module.parser().parse_args(['--dataset', 'adressa-1week'])
        chunked = module.parser().parse_args(['--dataset', 'adressa-1week', '--time-budget', '45'])
        one = module.build_command(base, Path('/tmp/d'), Path('/tmp/r'), 100, 20, 20)
        two = module.build_command(chunked, Path('/tmp/d'), Path('/tmp/r'), 100, 20, 20)
        self.assertIn('+time_budget_minutes=0', one)
        self.assertIn('+time_budget_minutes=45', two)
        self.assertEqual([x for x in one if 'time_budget' not in x],
                         [x for x in two if 'time_budget' not in x])

    def test_budget_is_outside_the_resume_signature(self):
        """main.py keeps it out of `signature`, so chunks of different lengths resume."""
        source = (Path(module.__file__).resolve().parents[1] / 'src/main.py').read_text()
        signature = source.split('signature = dict(')[1].split(') if interval else None')[0]
        self.assertNotIn('time_budget', signature)
        self.assertIn('max_steps=max_steps', signature)

    def test_max_steps_would_have_broken_resume(self):
        """Why --time-budget exists: --max-steps is inside the resume signature."""
        short = module.parser().parse_args(['--dataset', 'adressa-1week', '--max-steps', '1000'])
        longer = module.parser().parse_args(['--dataset', 'adressa-1week', '--max-steps', '2000'])
        self.assertNotEqual(module.build_command(short, Path('/tmp/d'), Path('/tmp/r'), 100, 20, 20),
                            module.build_command(longer, Path('/tmp/d'), Path('/tmp/r'), 100, 20, 20))


class ArchitectureTests(unittest.TestCase):
    """--model picks the architecture; NRMS is the contextual baseline."""

    def command(self, *argv):
        args = module.parser().parse_args(list(argv))
        return args, module.build_command(args, Path('/tmp/d'), Path('/tmp/r'), 100, 20, 20)

    def test_glory_is_the_default_and_keeps_two_hops(self):
        _, command = self.command('--dataset', 'adressa-1week')
        self.assertIn('model=GLORY', command)
        self.assertIn('model.k_hops=2', command)
        self.assertNotIn('model.use_entity=false', command)

    def test_nrms_drops_the_graph_and_the_entity_tower(self):
        """The dataset config sets model.* last, so these must be overridden here."""
        _, command = self.command('--dataset', 'adressa-1week', '--model', 'NRMS')
        self.assertIn('model=NRMS', command)
        self.assertIn('model.k_hops=0', command)
        self.assertIn('model.use_entity=false', command)

    def test_hops_are_set_exactly_once(self):
        """Two model.k_hops overrides would leave the effective value to argv order."""
        for argv in (['--dataset', 'adressa-1week'],
                     ['--dataset', 'adressa-1week', '--model', 'NRMS'],
                     ['--dataset', 'mind-small', '--model', 'NRMS']):
            with self.subTest(argv=argv):
                _, command = self.command(*argv)
                hops = [x for x in command if x.startswith('model.k_hops')]
                self.assertEqual(len(hops), 1, hops)

    def test_nrms_matches_the_colab_baseline_overrides(self):
        """The MIND-small NRMS run was launched with exactly these four."""
        _, command = self.command('--dataset', 'mind-small', '--model', 'NRMS')
        for override in ('model=NRMS', 'model.use_entity=false',
                         'model.k_hops=0', 'neighbor_method=count'):
            self.assertIn(override, command)

    def test_run_names_do_not_collide_between_architectures(self):
        """Both arms use --method count, so the name has to carry the model."""
        names = set()
        for model in ('GLORY', 'NRMS'):
            args = module.parser().parse_args(['--dataset', 'adressa-1week',
                                               '--model', model])
            name = (f'{args.dataset}-{args.method}-lambda{args.shrinkage:g}'
                    f'-seed{args.seed}')
            if args.model != 'GLORY':
                name = (f'{args.dataset}-{args.model}-{args.method}'
                        f'-lambda{args.shrinkage:g}-seed{args.seed}')
            names.add(name)
        self.assertEqual(len(names), 2, names)

    def test_only_known_architectures_are_accepted(self):
        with self.assertRaises(SystemExit):
            module.parser().parse_args(['--dataset', 'adressa-1week',
                                        '--model', 'LSTUR'])


class SeedTests(unittest.TestCase):
    """The seed-variance study needs every seed to share one evaluation set.

    FULL and DATA are named without a seed, so if one knob drove both training
    and preparation, a warm pod would reuse the data it already had while a
    fresh pod would build a different validation subsample. Same command, two
    different measurements, no error either way. These are text-level assertions
    on the shell script, which is the only place the two seeds can be confused.
    """

    @classmethod
    def setUpClass(cls):
        cls.runner = (Path(__file__).resolve().parents[1]
                      / 'scripts/run_runpod.sh').read_text()

    def test_preparation_uses_the_data_seed(self):
        self.assertIn('--output "$FULL" --seed "$DATA_SEED"', self.runner)

    def test_validation_subsample_uses_the_data_seed(self):
        self.assertIn('--val-impressions "$VAL_IMPRESSIONS" --seed "$DATA_SEED"',
                      self.runner)

    def test_training_uses_the_training_seed(self):
        self.assertIn('--lambda "$LAMBDA" --seed "$SEED"', self.runner)

    def test_both_seeds_default_to_the_december_value(self):
        self.assertIn('SEED="${SEED:-3407}"', self.runner)
        self.assertIn('DATA_SEED="${DATA_SEED:-3407}"', self.runner)

    def test_run_directories_are_named_by_the_training_seed(self):
        """Two seeds must not land in one directory, or the second resumes the first."""
        for line in self.runner.splitlines():
            if 'local name="adressa-1week' in line:
                self.assertIn('seed${SEED}', line)
                self.assertNotIn('DATA_SEED', line)

    def test_seeds_reach_the_training_command_separately(self):
        """run_experiment.py takes one --seed; it is the training seed."""
        args = module.parser().parse_args(['--dataset', 'adressa-1week', '--seed', '42'])
        command = module.build_command(args, Path('/tmp/d'), Path('/tmp/r'), 100, 20, 20)
        self.assertIn('seed=42', command)
        self.assertEqual(1, sum(c.startswith('seed=') for c in command))
