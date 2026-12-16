"""Compare the port directly with sumo_merge's unchanged evaluator, if present."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))


class LegacyRiskEquivalenceTests(unittest.TestCase):
    def test_original_evaluator_matches_for_rotated_and_crossing_trajectories(self):
        source=BASE.parent/'dreamer_huifang_10_21/embodied/envs/risk_cost.py'
        if not source.is_file():self.skipTest('Original Dreamer evaluator not installed alongside cosim')
        try:
            from scipy.stats import chi2
        except ImportError:self.skipTest('Comparison requires a working SciPy; runtime risk does not')
        spec=importlib.util.spec_from_file_location('original_risk_reference',str(source))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        from python_onsite.risk_cost import TrajectoryRiskEvaluator
        original,ported=module.TrajectoryRiskEvaluator(),TrajectoryRiskEvaluator()
        rng=np.random.RandomState(412)
        def trajectory(identifier):
            return dict(id=str(identifier),type='vehicle',pos_list=rng.normal(0,2,(15,2)),
                v_list=rng.uniform(0,12,15),orientation_list=rng.uniform(-np.pi,np.pi,15),
                shape=dict(length=4.5,width=1.8),dt=.1)
        for _ in range(12):
            ego=trajectory('ego');others=[trajectory(i) for i in range(3)]
            self.assertAlmostEqual(original.total_costs(ego,others),ported.total_costs(ego,others),places=13)
        for distance in (0.,.1,1.,3.,5.,10.):
            self.assertAlmostEqual(ported.prob_with_mahalanobis_chi_squared([0,0],[distance,0]),
                1-chi2.cdf(distance**2,df=2),places=15)


if __name__=='__main__':unittest.main()
