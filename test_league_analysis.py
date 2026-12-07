import unittest
import numpy as np
from league_analysis import load,season_summary,associations
class Tests(unittest.TestCase):
    def test_original_keys(self):
        f,q=load();self.assertEqual(len(f),1078);self.assertEqual(f.competition.nunique(),5);self.assertEqual(f.season.nunique(),11)
    def test_season_totals(self):
        f,_=load();s=season_summary(f);self.assertEqual(len(s),55);self.assertEqual(s.teams.sum(),len(f));self.assertTrue((s.goals_per_match>0).all())
    def test_per_match_and_rank(self):
        f,_=load();np.testing.assert_allclose(f.ppg,f.points/f.games);self.assertTrue(f.rank_percentile.between(0,1).all())
    def test_associations(self):
        f,_=load();a=associations(f);self.assertTrue(a.rho.between(-1,1).all());self.assertTrue((a.n>=5).all())
if __name__=="__main__":unittest.main()
