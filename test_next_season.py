import unittest
import pandas as pd
from next_season import consecutive,fit_predict,PREDICTORS
from league_analysis import load
class Tests(unittest.TestCase):
    def test_consecutive_only(self):
        f,_=load();pairs=consecutive(f)
        self.assertTrue((pairs.year>=2011).all())
        self.assertFalse(pairs.duplicated(["competition","squad","year"]).any())
        self.assertLess(len(pairs),len(f))
    def test_prediction_ignores_current_target(self):
        f,_=load();pairs=consecutive(f);tr=pairs.loc[pairs.year.lt(2019)];te=pairs.loc[pairs.year.eq(2019)].copy()
        a=fit_predict(tr,te,10);te["actual"]=999
        self.assertEqual(a.tolist(),fit_predict(tr,te,10).tolist())
if __name__=="__main__":unittest.main()
