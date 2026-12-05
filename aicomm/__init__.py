"""Deprecated AIComm import/command compatibility for the 0.5 transition."""
import importlib
import importlib.abc
import importlib.util
import sys
import warnings
import aicomm_benchmark
warnings.warn("aicomm is deprecated; use aicomm_benchmark", DeprecationWarning, stacklevel=2)
__version__ = aicomm_benchmark.__version__
class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("aicomm.__main__", "aicomm.dl_comm_main") or not fullname.startswith("aicomm."):
            return None
        name = "aicomm_benchmark." + fullname[len("aicomm."):]
        if name == "aicomm_benchmark.dl_comm_main":
            name = "aicomm_benchmark.aicomm_main"
        spec = importlib.util.find_spec(name)
        if spec is None:
            return None
        result = importlib.util.spec_from_loader(fullname, self, is_package=spec.submodule_search_locations is not None)
        result.loader_state = name
        return result
    def create_module(self, spec):
        module = importlib.import_module(spec.loader_state)
        self._original = (module.__spec__, module.__loader__)
        return module
    def exec_module(self, module):
        module.__spec__, module.__loader__ = self._original
    def get_code(self, fullname):
        name = "aicomm_benchmark." + fullname[len("aicomm."):]
        if name == "aicomm_benchmark.dl_comm_main":
            return compile("from aicomm_benchmark.aicomm_main import main\nmain()\n", "<legacy-entry>", "exec")
        spec = importlib.util.find_spec(name)
        return spec.loader.get_code(name)
sys.meta_path.insert(0, _Alias())
def main():
    warnings.warn("aicomm command is deprecated; use aicomm_benchmark", FutureWarning, stacklevel=2)
    from aicomm_benchmark.aicomm_main import main as run
    return run()
