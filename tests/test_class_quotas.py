import unittest
import numpy as np
from experiment_sampling import SamplingConfig, class_quotas, sample_experiment_indices
import test_sampling_experiments as integration
from pathlib import Path
import tempfile
import pickle


class QuotaTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.repeat(np.arange(10), [200,158,126,100,79,63,50,40,32,20])

    def test_fixed_budget_bounds_and_tail_protection(self):
        for group in "EF":
            for strength in [0, .3, 1]:
                config=SamplingConfig(group=group,quota_strength=strength)
                for seed in range(20):
                    error=np.random.default_rng(seed).random(10)
                    q=class_quotas(self.labels,11,config,error)
                    self.assertEqual(q.sum(),200)
                    self.assertTrue(np.all(q>=5))
                    self.assertTrue(np.all(q<=np.bincount(self.labels)))
                    self.assertTrue(np.all(q[7:]>=20))
                    indices=sample_experiment_indices(self.labels,np.random.default_rng(seed),None,11,config,class_difficulty=error)
                    self.assertEqual(len(np.unique(indices)),200)
                    np.testing.assert_array_equal(np.bincount(self.labels[indices]),q)
                if strength==0:np.testing.assert_array_equal(q,np.full(10,20))

    def test_harder_class_gets_more_and_warmup_is_balanced(self):
        config=SamplingConfig(group='F')
        errors=np.array([1.,.1,.1,.1,.1,.1,.1,.1,.1,.1])
        q=class_quotas(self.labels,11,config,errors)
        self.assertGreater(q[0],q[1])
        np.testing.assert_array_equal(class_quotas(self.labels,10,config,errors),np.full(10,20))
        np.testing.assert_array_equal(class_quotas(self.labels,11,config,np.zeros(10)),np.full(10,20))

    def test_original_signature_unchanged(self):
        for group in 'ABCD':
            self.assertNotIn('quota_strength',SamplingConfig(group=group).signature())

    def test_E_F_resume_matches_full(self):
        helper=integration.EvolutionIntegrationTests()
        helper.setUpClass()
        with tempfile.TemporaryDirectory(dir='.') as folder:
            for group in 'EF':
                full=helper.run_evolution(str(Path(folder)/f'{group}_full.pkl'),group)
                split=str(Path(folder)/f'{group}_split.pkl')
                with self.assertRaisesRegex(RuntimeError,'Simulated interruption'):
                    helper.run_evolution(split,group,stop_after=2)
                with open(split,'rb') as handle:checkpoint=pickle.load(handle)
                resumed=helper.run_evolution(split,group,start=3,checkpoint=checkpoint)
                for expected,actual in zip(full['sampling_history'],resumed['sampling_history']):
                    np.testing.assert_array_equal(expected['selected_counts'],actual['selected_counts'])
                    np.testing.assert_array_equal(expected['class_quotas'],actual['class_quotas'])
                np.testing.assert_array_equal(full['class_difficulty_ema'],resumed['class_difficulty_ema'])


if __name__=='__main__':unittest.main()
