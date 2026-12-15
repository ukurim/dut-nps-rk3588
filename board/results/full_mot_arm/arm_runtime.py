"""Project-scoped Python 3.8 compatibility. The online tracker never invokes GT scoring."""
import __future__
import importlib.machinery
import importlib.util
import itertools
from pathlib import Path
import sys
import types

SOURCE = Path(__file__).resolve().parents[3]/'host/source'

def zip_compat(*args, strict=False):
    if not strict:
        return zip(*args)
    def checked():
        marker = object()
        for row in itertools.zip_longest(*args, fillvalue=marker):
            if any(item is marker for item in row):
                raise ValueError('zip arguments have different lengths')
            yield row
    return checked()

class Loader(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        module.zip = zip_compat
        if module.__name__.startswith("association_research"):
            code = compile(self.get_source(module.__name__), self.path, "exec",
                           flags=__future__.annotations.compiler_flag, dont_inherit=True)
            exec(code, module.__dict__)
        else:
            super().exec_module(module)

class ProjectModules:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if not name.startswith(('association_research','ultralytics')):
            return None
        spec = importlib.machinery.PathFinder.find_spec(name,path,target)
        if spec and isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            spec.loader = Loader(name, spec.origin)
        return spec

def install():
    if sys.version_info < (3,10):
        sys.meta_path.insert(0, ProjectModules())

def tracker(conn, protocol, seq, frames):
    # The two tracking modules import an offline evaluator on startup. Defer
    # importing its training/plotting dependencies until evaluation is called.
    def evaluate(*args, **kwargs):
        spec = importlib.util.spec_from_file_location('offline_evaluate',SOURCE/'association_research/evaluate.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.evaluate(*args, **kwargs)
    scoring = types.ModuleType('evaluate')
    scoring.evaluate = evaluate
    sys.modules['evaluate'] = scoring
    from association_research.chapter5_deployment_20261112.shared_appearance.stream_shared_cpu import worker
    worker(conn, protocol, seq, frames)
