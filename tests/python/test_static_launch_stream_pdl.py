"""Check serving launches default to plain launches without requiring a GPU."""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "static_schedule", os.path.join(HERE, "..", "..", "python", "mirage", "mpk", "static_schedule.py"))
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)


class FakeModule:
    def __init__(self):
        self.log = []

    def launch_stream_func(self, stream, pdl):
        self.log.append((stream, pdl))


def test_default_and_explicit_pdl():
    module = FakeModule()
    a = ss.StaticKernel(module, 1, "", "")
    b = ss.StaticKernel(module, 1, "", "")
    for kernel in (a, a, b, a):
        kernel.launch_stream(7)
    a.launch_stream(8)
    a.launch_stream(7, pdl=True)
    assert module.log == [(7, False)] * 4 + [(8, False), (7, True)]


if __name__ == "__main__":
    test_default_and_explicit_pdl()
    print("ok")
