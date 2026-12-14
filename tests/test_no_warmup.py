import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiment_sampling import SamplingConfig, class_quotas, sample_experiment_indices
import test_sampling_experiments as integration


class NoWarmupTests(unittest.TestCase):
    def test_first_generation_is_random_20_per_class_then_strategies_activate(self):
        labels=np.repeat(np.arange(10),[200,158,126,100,79,63,50,40,32,20])
        for group in 'FGH':
            config=SamplingConfig(group=group,warmup=0)
            self.assertEqual(config.random_initial_generations,1)
            np.testing.assert_array_equal(class_quotas(labels,1,config,np.zeros(10)),[20]*10)
            indices=sample_experiment_indices(labels,np.random.default_rng(3),None,1,config)
            np.testing.assert_array_equal(np.bincount(labels[indices]),[20]*10)
            self.assertEqual(len(np.unique(indices)),200)
            self.assertEqual(config.signature()['strategy_start_generation'],2)
            self.assertEqual(config.signature()['initial_random_generations'],1)
            self.assertNotIn('initial_random_generations',SamplingConfig(group=group).signature())
            if group in 'FG':
                np.testing.assert_array_equal(class_quotas(labels,2,config,[.8]*10),np.minimum(160,np.bincount(labels)))
            else:
                with self.assertRaises(ValueError):class_quotas(labels,2,config,[.8]*10)

    def test_all_three_resume_after_initialization_and_use_first_generation_errors(self):
        helper=integration.EvolutionIntegrationTests();helper.setUpClass()
        with tempfile.TemporaryDirectory(dir='.') as folder:
            baseline=helper.run_evolution(str(Path(folder)/'A.pkl'),'A')
            for group in 'FGH':
                full=helper.run_evolution(str(Path(folder)/(group+'_full.pkl')),group,warmup=0)
                np.testing.assert_array_equal(full['sampling_history'][0]['selected_counts'],baseline['sampling_history'][0]['selected_counts'])
                np.testing.assert_array_equal(full['sampling_history'][0]['class_quotas'],[20]*10)
                self.assertEqual(full['sampling_history'][1]['sampling_mode'],group)
                if group in 'FG':
                    errors=1-full['metrics_history'][0]['mean_class_recalls']
                    expected=np.clip(np.ceil(25*errors),5,25).astype(int)
                    np.testing.assert_array_equal(full['sampling_history'][1]['class_quotas'],expected)
                else:
                    self.assertTrue(np.all(full['sampling_history'][1]['class_quotas']>20))
                    for c,row in enumerate(full['sampling_history'][1]['classes']):
                        self.assertAlmostEqual(row['allocation_error_previous_generation'],1-full['metrics_history'][0]['mean_class_recalls'][c])
                path=str(Path(folder)/(group+'_split.pkl'))
                with self.assertRaisesRegex(RuntimeError,'Simulated interruption'):
                    helper.run_evolution(path,group,warmup=0,stop_after=1)
                with open(path,'rb') as f:checkpoint=pickle.load(f)
                resumed=helper.run_evolution(path,group,start=2,checkpoint=checkpoint,warmup=0)
                for expected,actual in zip(full['sampling_history'],resumed['sampling_history']):
                    np.testing.assert_array_equal(expected['selected_counts'],actual['selected_counts'])
                    np.testing.assert_array_equal(expected['class_quotas'],actual['class_quotas'])
                for key in ['class_error_totals','class_seen_totals','class_difficulty_ema','h_class_errors']:
                    np.testing.assert_array_equal(full[key],resumed[key])
                if group=='H':
                    for a,b in zip(full['h_active_subsets'],resumed['h_active_subsets']):np.testing.assert_array_equal(a,b)


if __name__=='__main__':unittest.main()
