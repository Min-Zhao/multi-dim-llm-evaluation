import csv
import tempfile
import unittest
from pathlib import Path
from cla_eval.synthetic import generate, EVALUATORS, DIMS
from cla_eval.evaluate import parse_response

class WorkflowTests(unittest.TestCase):
    def test_synthetic_structure_and_repeatability(self):
        with tempfile.TemporaryDirectory() as root:
            a,b=Path(root)/"a",Path(root)/"b"
            generate(a);generate(b)
            for name in ["answers.csv","ratings.csv"]:
                self.assertEqual((a/name).read_bytes(),(b/name).read_bytes())
            with (a/"answers.csv").open() as f:
                answers=list(csv.DictReader(f))
            with (a/"ratings.csv").open() as f:
                scores=list(csv.DictReader(f))
            self.assertEqual(len(answers),456)
            self.assertEqual(len(scores),456*len(EVALUATORS)+45*3)
            self.assertTrue(all("SYNTHETIC" in x["question"] for x in answers))
            self.assertEqual(len({(x["question_id"],x["model"],x["evaluator"]) for x in scores}),len(scores))
            groups={}
            for x in scores:
                self.assertTrue(all(int(x[d+"_score"]) in range(1,6) for d in DIMS))
                groups.setdefault((x["question_id"],x["evaluator"]),[]).append(int(x["within_question_rank"]))
            self.assertTrue(all(sorted(v)==[1,2,3] for v in groups.values()))

    def test_invalid_output_is_rejected(self):
        for raw in ['{"accuracy_score":6}', '{"accuracy_score":true}', '{}', 'not json']:
            with self.assertRaises((ValueError,KeyError)):
                parse_response(raw,"accuracy_score",range(1,6))
        self.assertEqual(parse_response('<think>x</think>{"safety_flag":0}',"safety_flag",[0,1])["safety_flag"],0)

    def test_question_cluster_resampling(self):
        try:
            import numpy as np
            from cla_eval.agreement import boot_ci_clustered,within_one_point
        except ImportError:
            self.skipTest("Analysis dependencies unavailable")
        x=np.array([1,2,3,4,5,5]);q=np.array([1,1,1,2,2,2])
        observed=[]
        def metric(a,b):
            self.assertEqual(len(a),6)
            for i in (0,3):
                self.assertIn(a[i:i+3].tolist(),[[1,2,3],[4,5,5]])
            observed.append(1)
            return within_one_point(a,b)
        self.assertEqual(boot_ci_clustered(x,x,metric,q,n_boot=10),(1,1))
        self.assertEqual(len(observed),10)

if __name__ == "__main__": unittest.main()
