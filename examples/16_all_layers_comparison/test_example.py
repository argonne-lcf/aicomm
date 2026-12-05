import importlib.util, pathlib, unittest
ROOT = pathlib.Path(__file__).parent
class ConfigTests(unittest.TestCase):
    def test_all_seven_layers_and_two_scales(self):
        self.assertTrue((ROOT / "standalone.py").exists(), "standalone driver missing")
        spec = importlib.util.spec_from_file_location("driver", ROOT / "standalone.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        c = m.load_config(ROOT / "config.yaml")
        self.assertEqual(set(c["layers"]), {"fi", "osu", "native_nccl", "cuda", "torch_dist", "torchcomms", "nixl"})
        self.assertEqual(c["scales"], [1, 2])
        self.assertEqual(len(m.plan(c, ["node-b", "node-a"], ROOT / "run")), 52)
class ExecutionTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("driver", ROOT / "standalone.py")
        self.m = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.m)
    def test_no_data_is_failure(self):
        self.assertTrue(hasattr(self.m, "score"), "score missing")
        self.assertEqual(self.m.score("native_nccl", "", 0, 1)["status"], "FAIL")
    def test_subprocess_timeout_missing_and_failure(self):
        import tempfile, sys
        self.assertTrue(hasattr(self.m, "execute"), "execute missing")
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            self.assertEqual(self.m.execute(["/not/a/real/dependency"], p/"a", .1)["status"], "UNAVAILABLE")
            self.assertEqual(self.m.execute([sys.executable, "-c", "import time; time.sleep(5)"], p/"b", .05)["status"], "TIMEOUT")
            self.assertEqual(self.m.execute([sys.executable, "-c", "raise SystemExit(4)"], p/"c", 2)["exit_code"], 4)
    def test_corruption_dominates_measurement(self):
        self.assertTrue(hasattr(self.m, "score"), "score missing")
        text = "LAYER=cpp_ccl OP=allreduce BYTES=1024 T_MED=0.001 ALGBW=1024000 BUSBW=1024000 CHECKS=100 FAILURES=1 VERIFIED_ITERS=25 STATUS=PASS"
        self.assertEqual(self.m.score("native_nccl", text, 0, 1)["status"], "FAIL")
    def test_native_metrics_and_checks(self):
        self.assertTrue(hasattr(self.m, "score"), "score missing")
        text = "LAYER=cpp_ccl OP=allreduce BYTES=1024 T_MED=0.001 ALGBW=1024000 BUSBW=1024000 CHECKS=100 FAILURES=0 VERIFIED_ITERS=25 STATUS=PASS"
        result = self.m.score("native_nccl", text, 0, 1)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["measurements"][0]["time_ms"], 1.0)
    def test_config_rejects_bad_values_and_node_order(self):
        self.assertTrue(hasattr(self.m, "validate"), "validate missing")
        c = self.m.load_config(ROOT/"config.yaml"); c["iterations"] = 0
        with self.assertRaises(ValueError): self.m.validate(c)
        c = self.m.load_config(ROOT/"config.yaml")
        rows = self.m.plan(c, ["node-b", "node-a"], ROOT/"run")
        self.assertEqual(rows[0]["command"][5], "--hosts")
        self.assertEqual(rows[0]["command"][6], "node-b")
class WorkerTests(unittest.TestCase):
    def test_native_sources_preserve_full_verification(self):
        self.assertTrue((ROOT/"native/ccl_bench.cpp").exists(), "native NCCL source missing")
        source = (ROOT/"native/ccl_bench.cpp").read_text()
        self.assertIn("aicomm_correctness::verify", source)
        self.assertIn("AICOMM_WARMUP", source)
        self.assertIn("CORRECTNESS checks=", (ROOT/"native/pci_fixed_cuda.cu").read_text())
    def test_collective_expected_values(self):
        self.assertTrue((ROOT/"collective_worker.py").exists(), "verified worker missing")
        spec = importlib.util.spec_from_file_location("worker", ROOT/"collective_worker.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        self.assertEqual(m.pattern(2, 7, 3), 128 * 3 + 64 + 7 % 17)
        self.assertEqual(m.expected("allreduce", 0, 4, 0, 2, 4), sum(m.pattern(r, 0, 2) for r in range(4)))
        self.assertEqual(m.expected("allgather", 0, 4, 7, 2, 4), m.pattern(1, 3, 2))
        self.assertEqual(m.expected("sendrecv", 2, 4, 0, 2, 4), m.pattern(3, 0, 2))
    def test_fi_rank_and_memory_arguments(self):
        self.assertTrue((ROOT/"fi_worker.py").exists(), "FI worker missing")
        spec = importlib.util.spec_from_file_location("fi", ROOT/"fi_worker.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        args = m.command("fi_pingpong", "cxi", "host-b", 1024, 20, "device", 1)
        self.assertIn("cuda", args); self.assertEqual(args[-1], "host-b")
        self.assertNotIn("host-b", m.command("fi_pingpong", "cxi", "host-b", 1024, 20, "host", 0))
class DriverTests(unittest.TestCase):
    def test_dry_run_deterministic_case_count_no_success_claim(self):
        import subprocess, sys, tempfile, json
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run([sys.executable,str(ROOT/"standalone.py"),"--dry-run","--hosts","node-b,node-a","--out",tmp],capture_output=True,text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((pathlib.Path(tmp)/"cases.json").exists(), "driver did not create plan")
            cases=json.loads((pathlib.Path(tmp)/"cases.json").read_text())
            self.assertEqual(len(cases),52)
            self.assertNotIn("PASS",proc.stdout)
            for case in cases:
                self.assertNotIn("examples/21",str(case))
                self.assertNotIn("tools/run",str(case))
    def test_fi_measurements_parse_units(self):
        spec=importlib.util.spec_from_file_location("driver",ROOT/"standalone.py")
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        line="1m 20 40m 0.02 16.0 500.0 0.002"
        result=m.score("fi",line,0,1,cell="host_1048576")
        self.assertEqual(result["status"],"PASS")
        self.assertEqual(result["measurements"][0]["time_ms"],0.5)
        self.assertEqual(result["measurements"][0]["aggregate_GBps"],2.0)
class TaraRegressionTests(unittest.TestCase):
    def setUp(self):
        spec=importlib.util.spec_from_file_location("driver",ROOT/"standalone.py")
        self.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.m)
    def test_actual_fi_eight_column_MBsec(self):
        text="bytes #sent #ack total time MB/sec usec/xfer Mxfers/sec\n1m 20 =20 40m 0.00s 20370.59 51.47 0.02\n1m 20 =20 40m 0.00s 20223.26 51.85 0.02"
        r=self.m.score("fi",text,0,2,cell="host_1048576")
        self.assertEqual(r["status"],"PASS")
        self.assertAlmostEqual(r["measurements"][0]["aggregate_GBps"],20.37059)
        self.assertEqual(self.m.score("fi","prov_name: cxi\ncaps: [FI_HMEM]",0,1,cell="inventory_device")["status"],"CAPABILITY")
    def test_cuda_expected_count_and_local_nccl(self):
        c=self.m.load_config(ROOT/"config.yaml");rows=self.m.plan(c,["b","a"],ROOT/"r")
        cuda=next(x for x in rows if x["layer"]=="cuda")
        self.assertEqual(cuda["expected"],24)
        case=next(x for x in rows if x["layer"]=="torch_dist")
        self.assertEqual(self.m.environment(c,case)["NCCL_NET"],"Socket")
    def test_fi_validation_and_torchcomms_batch(self):
        spec=importlib.util.spec_from_file_location("fi",ROOT/"fi_worker.py")
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        self.assertIn("-c",m.command("binary","cxi","host",1024,20,"host",0))
        self.assertIn("batch_op_create",(ROOT/"collective_worker.py").read_text())
    def test_stale_directory_and_csv(self):
        import subprocess,sys,tempfile,csv
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp);(p/"measurements.json").write_text("{}")
            r=subprocess.run([sys.executable,str(ROOT/"standalone.py"),"--hosts","a,b","--out",tmp],capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0);self.assertFalse((p/"build").exists())
            records=[dict(layer="fi",status="UNSUPPORTED",measurements=[]),dict(layer="cuda",status="PASS",measurements=[dict(time_ms=.5,bytes=1024)])]
            self.m.write_tables(records,p)
            self.assertEqual(len(list(csv.DictReader((p/"results_summary.csv").read_text().splitlines()))),1)
            self.assertEqual(len(list(csv.DictReader((p/"launch_status.csv").read_text().splitlines()))),2)
if __name__ == "__main__": unittest.main()
