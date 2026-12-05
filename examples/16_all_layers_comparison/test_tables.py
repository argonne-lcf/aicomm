import importlib.util
import tempfile
import csv
from pathlib import Path
import unittest
p=Path(__file__).with_name('standalone.py')
s=importlib.util.spec_from_file_location('d',p);d=importlib.util.module_from_spec(s);s.loader.exec_module(d)
class Tables(unittest.TestCase):
 def test_actual_metrics_and_status_are_separate(self):
  with tempfile.TemporaryDirectory() as tmp:
   records=[dict(layer='native_nccl',cell='collectives',nodes=2,ranks=8,memory='device',placement='cross-node',status='PASS',reason='verified',exit_code=0,measurement_count=1,measurements=[dict(operation='allreduce',bytes=1024,time_ms=2.0,algbw_GBps=0.000512,checks=8)]),dict(layer='nixl',cell='WRITE',nodes=2,ranks=2,memory='VRAM',placement='cross-node',status='UNSUPPORTED',reason='backend WRITE',exit_code=None,measurement_count=0,measurements=[])]
   d.write_tables(records,Path(tmp))
   with (Path(tmp)/'results_summary.csv').open() as stream: metrics=list(csv.DictReader(stream))
   with (Path(tmp)/'launch_status.csv').open() as stream: statuses=list(csv.DictReader(stream))
   self.assertEqual(len(metrics),1);self.assertEqual(len(statuses),2)
   self.assertEqual(metrics[0]['time_ms'],'2.0');self.assertEqual(metrics[0]['operation'],'allreduce')
   self.assertEqual(statuses[1]['status'],'UNSUPPORTED')
if __name__=='__main__':unittest.main()
