import copy
import unittest

import numpy as np

from src.comparison_results import validate_comparison
from src.sensor_comparison import summarize_runs


class PairedSummaryTests(unittest.TestCase):
    @staticmethod
    def run_value(seed,f1):
        return {'seed':seed,'metrics':{k:f1 for k in ('accuracy','precision','recall','f1_macro','mae_exp')}}

    def test_delta_pairs_seed_ids_instead_of_list_positions(self):
        before=[self.run_value(1,.6),self.run_value(2,.8)]
        after=[self.run_value(2,.7),self.run_value(1,.9)]
        value=summarize_runs(after,before)
        np.testing.assert_allclose(value['paired_delta_f1'],[-.1,.3])
        self.assertAlmostEqual(value['delta_f1'],.1)
        self.assertAlmostEqual(value['delta_f1_std'],.2)

    def test_missing_or_duplicate_seeds_are_rejected(self):
        with self.assertRaises(ValueError):
            summarize_runs([self.run_value(1,.8)],[self.run_value(2,.8)])
        with self.assertRaises(ValueError):
            summarize_runs([self.run_value(1,.8),self.run_value(1,.7)])

    def fixture(self):
        # Synthetic fixture only; no generated fixture is exported to dashboard artifacts.
        runs=[{'seed':s,'epochs_run':3,'confusion':np.eye(4,dtype=int).tolist(),
               'metrics':{'accuracy':1.,'precision':1.,'recall':1.,'f1_macro':1.,'mae_exp':0.}}
              for s in [1,2]]
        rows=[]
        for name in ['All channels','Before: legacy sensor score','After: sensor characteristics']:
            rows.append({'experiment':name,'n_features':1,'selected_features':['S1_Temp'],
                         **summarize_runs(copy.deepcopy(runs),runs if name.startswith('After') else None)})
        return {'schema_version':1,'status':'complete','protocol':{'seeds':[1,2],'test_samples':4,'final_epochs':5},
                'characteristics':{'features':['S1_Temp']},'comparison':rows,'sensor_experiments':[],
                'objective_trials':[{'validation_f1':score,'summary':{'selected_features':['S1_Temp']}}
                                    for score in [.9,.8,.95]],'selected_trial':2}

    def test_checks_results_against_actual_confusion_counts(self):
        result=self.fixture()
        validate_comparison(result)
        result['comparison'][2]['runs'][0]['confusion'][0][0]=0
        with self.assertRaises(ValueError):validate_comparison(result)

    def test_rejects_wrong_delta_or_selection_using_test_score(self):
        result=self.fixture()
        result['comparison'][2]['delta_f1']=.1
        with self.assertRaises(ValueError):validate_comparison(result)
        result=self.fixture()
        result['selected_trial']=1
        with self.assertRaises(ValueError):validate_comparison(result)


if __name__=='__main__':unittest.main()
