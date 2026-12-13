import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiment_sampling import SamplingConfig, expand_random_subset, sample_experiment_indices
import test_sampling_experiments as integration


class ExpansionTests(unittest.TestCase):
    def test_class_difficulty_controls_additions_and_old_images_stay(self):
        labels=np.repeat(np.arange(10),120)
        active=np.concatenate([np.flatnonzero(labels==c)[:20] for c in range(10)])
        selected=expand_random_subset(labels,active,[.2]*5+[.6]*5,np.random.default_rng(4))
        np.testing.assert_array_equal(np.bincount(labels[selected]),[25]*5+[35]*5)
        self.assertTrue(set(active)<=set(selected))
        self.assertEqual(len(selected),len(np.unique(selected)))
        second=expand_random_subset(labels,selected,[.2]*5+[.6]*5,np.random.default_rng(5))
        self.assertTrue(set(selected)<=set(second))
        self.assertGreater(len(second),len(selected))

    def test_capacity_zero_error_and_missing_signal(self):
        labels=np.repeat(np.arange(10),[30]*9+[20])
        active=np.concatenate([np.flatnonzero(labels==c)[:20] for c in range(10)])
        np.testing.assert_array_equal(expand_random_subset(labels,active,None,np.random.default_rng(0)),active)
        selected=expand_random_subset(labels,active,[0]*10,np.random.default_rng(0))
        np.testing.assert_array_equal(np.bincount(labels[selected]),[21]*9+[20])
        # A single hard class receives all its remaining images if needed;
        # nonempty other classes still add their one-image minimum.
        selected=expand_random_subset(labels,active,[1]+[0]*9,np.random.default_rng(0))
        np.testing.assert_array_equal(np.bincount(labels[selected]),[30]+[21]*8+[20])
        full=np.arange(len(labels))
        self.assertEqual(set(expand_random_subset(labels,full,[1]*10,np.random.default_rng(0))),set(full))
        with self.assertRaises(ValueError):
            expand_random_subset(labels,active,[1.1]*10,np.random.default_rng(0))
        with self.assertRaises(ValueError):
            sample_experiment_indices(labels,np.random.default_rng(0),None,11,SamplingConfig(group='H'))

    def test_random_selection_is_reproducible_but_not_fixed_by_image_order(self):
        labels=np.repeat(np.arange(10),120)
        active=np.concatenate([np.flatnonzero(labels==c)[:20] for c in range(10)])
        a=expand_random_subset(labels,active,[.5]*10,np.random.default_rng(2))
        b=expand_random_subset(labels,active,[.5]*10,np.random.default_rng(2))
        c=expand_random_subset(labels,active,[.5]*10,np.random.default_rng(3))
        np.testing.assert_array_equal(a,b)
        self.assertNotEqual(set(a),set(c))

    def test_warmup_matches_A_and_saved_subsets_resume_exactly(self):
        helper=integration.EvolutionIntegrationTests();helper.setUpClass()
        with tempfile.TemporaryDirectory(dir='.') as folder:
            a=helper.run_evolution(str(Path(folder)/'A.pkl'),'A',warmup=2)
            full=helper.run_evolution(str(Path(folder)/'H.pkl'),'H',warmup=2)
            for i in range(2):
                np.testing.assert_array_equal(a['sampling_history'][i]['selected_counts'],full['sampling_history'][i]['selected_counts'])
            path=str(Path(folder)/'split.pkl')
            with self.assertRaisesRegex(RuntimeError,'Simulated interruption'):
                helper.run_evolution(path,'H',warmup=2,stop_after=2)
            with open(path,'rb') as f:checkpoint=pickle.load(f)
            initial=[x.copy() for x in checkpoint['h_active_subsets']]
            resumed=helper.run_evolution(path,'H',start=3,checkpoint=checkpoint,warmup=2)
            for old,expected,actual in zip(initial,full['h_active_subsets'],resumed['h_active_subsets']):
                self.assertTrue(set(old)<=set(actual))
                np.testing.assert_array_equal(expected,actual)
            np.testing.assert_array_equal(full['h_class_errors'],resumed['h_class_errors'])
            for expected,actual in zip(full['sampling_history'],resumed['sampling_history']):
                np.testing.assert_array_equal(expected['selected_counts'],actual['selected_counts'])
                np.testing.assert_array_equal(expected['class_quotas'],actual['class_quotas'])
            for c,row in enumerate(full['sampling_history'][2]['classes']):
                self.assertAlmostEqual(row['allocation_error_previous_generation'],1-full['metrics_history'][1]['mean_class_recalls'][c])
                self.assertGreater(row['added_per_individual'],0)
            self.assertTrue(all(x['current_fitness_mean']>=0 for x in full['metrics_history']))
            self.assertNotIn('quota_ema',SamplingConfig(group='H').signature())


if __name__=='__main__':unittest.main()
