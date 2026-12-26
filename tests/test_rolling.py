import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from fraud.real import COLS
from fraud.rolling import split_windows, evaluate_window


def fixture():
    rng=np.random.default_rng(42)
    df=pd.DataFrame(rng.normal(size=(200,len(COLS))),columns=COLS)
    df.Time=np.arange(200)//2
    df.Amount=np.abs(df.Amount)
    df["Class"]=np.arange(200)%5==0
    return df


class RollingTests(unittest.TestCase):
    def test_strict_windows(self):
        df=fixture()
        windows=split_windows(df)
        self.assertEqual(len(windows),3)
        for parts in windows:
            for a,b in zip(parts[:-1],parts[1:]):
                self.assertEqual(a.stop,b.start)
                self.assertLess(df.Time.iloc[a.stop-1],df.Time.iloc[b.start])
        self.assertEqual(windows[0][-1].stop,windows[1][-1].start)
        self.assertEqual(windows[1][-1].stop,windows[2][-1].start)
        with self.assertRaises(ValueError):
            split_windows(df.iloc[::-1])
        with self.assertRaises(ValueError):
            split_windows(df.assign(Class=0))

    def test_no_test_label_leak(self):
        df=fixture()
        parts=split_windows(df)[0]
        families={"logistic":[("plain",lambda:LogisticRegression(max_iter=1000))]}
        a=evaluate_window(df,parts,families)
        changed=df.copy()
        changed.loc[parts[-1].start:parts[-1].stop-1,"Class"]=~changed.Class.iloc[parts[-1]]
        b=evaluate_window(changed,parts,families)
        for key in ("selected","development_ap","threshold","calibrated","validation_raw_cost","validation_calibrated_cost","test_scores"):
            self.assertEqual(a["models"]["logistic"][key],b["models"]["logistic"][key])
