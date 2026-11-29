import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.hybrid.paired_study import frames
from src.ml.prepare_plan import COMPONENTS, local_jobs


class CohortReplayTests(unittest.TestCase):
    def test_only_complete_unique_echo_pairs_in_designated_scenes(self):
        rows = [dict(segment='A', timestamp=100, laser=1, return_index=r, split='test',
                     path=f'{r}.npz') for r in (2, 1)]
        with TemporaryDirectory() as tmp:
            path = Path(tmp, 'manifest.json')
            path.write_text(json.dumps(rows))
            _, (first, second) = next(frames(path, 'test', ['A']))
            self.assertEqual((first['return_index'], second['return_index']), (1, 2))
            with self.assertRaises(ValueError):
                list(frames(path, 'test', ['B']))
            for bad in (rows[:1], rows + [dict(rows[0], path='copy.npz')]):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    list(frames(path, 'test', ['A']))

    def test_final_raw_plan_uses_official_validation_and_rejects_reused_scene(self):
        ledger = dict(final=['A'], previous_exposures=['B'])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for component in COMPONENTS.values():
                path = root / 'validation' / component / 'A.parquet'
                path.parent.mkdir(parents=True)
                path.touch()
            job, = local_jobs(ledger, [root], 'final')
            self.assertEqual(job['split'], 'test')
            self.assertEqual(job['segment'], 'A')
            self.assertTrue(all(Path(job[k]).is_file() for k in COMPONENTS))
            with self.assertRaises(ValueError):
                local_jobs(dict(ledger, previous_exposures=['A']), [root], 'final')
