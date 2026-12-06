import json
import tempfile
import unittest
from pathlib import Path
from compare_random_exploration import compare, METRICS
from experiment_sampling import SamplingConfig


class ExplorationComparisonTests(unittest.TestCase):
    def test_paired_difference_and_mismatch_rejection(self):
        with tempfile.TemporaryDirectory(dir='.') as folder:
            roots=[Path(folder)/'b4',Path(folder)/'b0']
            for root,exploration,score in zip(roots,[4,0],[51.,49.]):
                path=root/'cifar10'/'B'/'seed_1'/'result.json'
                path.parent.mkdir(parents=True)
                signature={'sampling':SamplingConfig(group='B',exploration=exploration).signature(),
                           'dataset':'cifar10','seed':1,'fitness':'fixed_macro_recall'}
                result={'seed':1,'ensemble_size':100,'requested_ensemble_size':100,
                        'experiment_signature':signature,**{metric:score for metric in METRICS}}
                path.write_text(json.dumps(result),encoding='utf-8')
            rows=compare(*roots,'cifar10')
            self.assertTrue(all(r['B4_minus_B0_mean_pp']==2. for r in rows))
            self.assertTrue(all(r['B4_wins']==1 for r in rows))
            path=roots[1]/'cifar10'/'B'/'seed_1'/'result.json'
            result=json.loads(path.read_text());result['experiment_signature']['sampling']['warmup']=5
            path.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError,'Other experimental settings differ'):
                compare(*roots,'cifar10')

    def test_missing_pairs_do_not_produce_a_conclusion(self):
        with tempfile.TemporaryDirectory(dir='.') as folder:
            with self.assertRaisesRegex(ValueError,'No completed paired'):
                compare(folder,folder,'cifar10')


if __name__=='__main__':unittest.main()
