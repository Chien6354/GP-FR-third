import unittest
import numpy as np
from experiment_sampling import SamplingConfig, class_quotas, sample_experiment_indices, accumulate_class_errors, half_class_error
import test_sampling_experiments as integration
from pathlib import Path
import tempfile
import pickle


class QuotaTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.repeat(np.arange(10), [200,158,126,100,79,63,50,40,32,20])

    def test_fixed_budget_bounds_and_tail_protection(self):
        for group in "EFG":
            for strength in [0, .3, 1]:
                config=SamplingConfig(group=group,quota_strength=strength)
                for seed in range(20):
                    error=np.random.default_rng(seed).random(10)
                    q=class_quotas(self.labels,11,config,error)
                    if group == 'E':self.assertEqual(q.sum(),200)
                    self.assertTrue(np.all(q>=5))
                    self.assertTrue(np.all(q<=np.bincount(self.labels)))
                    if group == 'E':self.assertTrue(np.all(q[7:]>=20))
                    indices=sample_experiment_indices(self.labels,np.random.default_rng(seed),None,11,config,class_difficulty=error)
                    self.assertEqual(len(np.unique(indices)),q.sum())
                    np.testing.assert_array_equal(np.bincount(self.labels[indices]),q)
                if strength==0 and group=='E':np.testing.assert_array_equal(q,np.full(10,20))

    def test_harder_class_gets_more_and_warmup_is_balanced(self):
        config=SamplingConfig(group='F')
        errors=np.array([1.,.1,.1,.1,.1,.1,.1,.1,.1,.1])
        q=class_quotas(self.labels,11,config,errors)
        self.assertGreater(q[0],q[1])
        np.testing.assert_array_equal(class_quotas(self.labels,10,config,errors),np.full(10,20))
        np.testing.assert_array_equal(class_quotas(self.labels,11,config,np.zeros(10)),np.full(10,5))

    def test_original_signature_unchanged(self):
        for group in 'ABCD':
            self.assertNotIn('quota_strength',SamplingConfig(group=group).signature())

    def test_E_F_resume_matches_full(self):
        helper=integration.EvolutionIntegrationTests()
        helper.setUpClass()
        with tempfile.TemporaryDirectory(dir='.') as folder:
            for group in 'EFG':
                full=helper.run_evolution(str(Path(folder)/f'{group}_full.pkl'),group)
                split=str(Path(folder)/f'{group}_split.pkl')
                with self.assertRaisesRegex(RuntimeError,'Simulated interruption'):
                    helper.run_evolution(split,group,stop_after=2)
                with open(split,'rb') as handle:checkpoint=pickle.load(handle)
                resumed=helper.run_evolution(split,group,start=3,checkpoint=checkpoint)
                for expected,actual in zip(full['sampling_history'],resumed['sampling_history']):
                    np.testing.assert_array_equal(expected['selected_counts'],actual['selected_counts'])
                    np.testing.assert_array_equal(expected['class_quotas'],actual['class_quotas'])
                for key in ('class_difficulty_ema','class_error_totals','class_seen_totals'):
                    np.testing.assert_array_equal(full[key],resumed[key])

    def test_F_direct_proportions_without_mixing_or_tail_floor(self):
        labels=np.repeat(np.arange(10),100)
        q=class_quotas(labels,11,SamplingConfig(group='F'),np.array([.1]*5+[.3]*5))
        np.testing.assert_array_equal(q,[10]*5+[30]*5)
        q=class_quotas(self.labels,11,SamplingConfig(group='F'),np.array([1.]*7+[.01]*3))
        self.assertTrue(np.all(q[7:] == 5))
        # Zero-error classes keep the CV minimum; no redistribution to meet a budget.
        q=class_quotas(self.labels,11,SamplingConfig(group='F'),np.array([0.]*9+[1.]))
        self.assertEqual(q.sum(),65)
        self.assertEqual(q[9],20)
        first=SamplingConfig(group='F').signature()
        self.assertEqual(first,SamplingConfig(group='F',quota_strength=1,quota_ema=1,tail_floor=5).signature())
        self.assertNotIn('quota_ema',first)
        self.assertIn('quota_rule',first)

    def test_cumulative_counts_weight_observations_not_generations(self):
        labels=np.arange(10);errors=np.zeros(10,dtype=np.int64);seen=errors.copy()
        accumulate_class_errors(labels,[{'valid':True,'sample_indices':[0,0,1],'errors':[1,0,1]}],errors,seen)
        accumulate_class_errors(labels,[{'valid':True,'sample_indices':[0],'errors':[1]},
            {'valid':False,'sample_indices':[0],'errors':[1]}],errors,seen)
        self.assertEqual(errors[0],2);self.assertEqual(seen[0],3)
        self.assertAlmostEqual(errors[0]/seen[0],2/3)

    def test_half_version_fixed_update_and_distinct_signature(self):
        state=half_class_error(None,[.6]*10)
        np.testing.assert_allclose(state,[.6]*10)
        state=half_class_error(state,[.7]*10)
        np.testing.assert_allclose(state,[.65]*10)
        state=half_class_error(state,[.9]*10)
        np.testing.assert_allclose(state,[.775]*10)
        config=SamplingConfig(group='G')
        self.assertNotEqual(config.signature(),SamplingConfig(group='F').signature())
        self.assertEqual(config.signature(),SamplingConfig(group='G',quota_ema=1,quota_strength=0,tail_floor=5).signature())
        labels=np.repeat(np.arange(10),100)
        np.testing.assert_array_equal(class_quotas(labels,11,config,[.1]*5+[.3]*5),[10]*5+[30]*5)

    def test_independent_counts_can_grow_or_shrink_without_redistribution(self):
        for group in 'FG':
            config=SamplingConfig(group=group)
            labels=np.repeat(np.arange(10),100)
            np.testing.assert_array_equal(class_quotas(labels,11,config,[.6]*10),[60]*10)
            np.testing.assert_array_equal(class_quotas(labels,11,config,[0.]*10),[5]*10)
            error=np.full(10,.2)
            before=class_quotas(labels,11,config,error)
            error[0]=.8
            after=class_quotas(labels,11,config,error)
            np.testing.assert_array_equal(before[1:],after[1:])
            self.assertEqual(after[0],80)
            # ceil, per-class capacity, and original-largest-class scale.
            error=np.full(10,.601)
            q=class_quotas(self.labels,11,config,error)
            np.testing.assert_array_equal(q,np.minimum(121,np.bincount(self.labels)))
            with self.assertRaises(ValueError):class_quotas(labels,11,config,[1.1]*10)


if __name__=='__main__':unittest.main()
