"""StaticKernel.launch_stream: a programmatic (PDL) launch never directly follows a launch of the same kernel on the stream.
A PDL launch's CTAs reset the kernel's buffers and counters before they wait for the previous kernel (core.cuh
kernel_begin), which can stall a previous launch of the same kernel that is still running on other SMs; launches of
other kernels (their own buffers) keep PDL.

Run: python tests/python/test_static_launch_stream_pdl.py (no GPU, no mirage build: the module is loaded from its file)."""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "static_schedule", os.path.join(HERE, "..", "..", "python", "mirage", "mpk", "static_schedule.py"))
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)


class FakeModule:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def launch_stream_func(self, stream, pdl):
        self.log.append((self.name, stream, pdl))


def kernel(log, name):
    return ss.StaticKernel(FakeModule(log, name), 1, "", "")


def test_same_kernel_back_to_back_is_plain():
    log = []
    a = kernel(log, "a")
    for _ in range(3):
        a.launch_stream(7, pdl=True)
    assert [p for _, _, p in log] == [True, False, False]


def test_alternating_kernels_keep_pdl():
    log = []
    a, b = kernel(log, "a"), kernel(log, "b")
    for _ in range(3):
        a.launch_stream(8, pdl=True)
        b.launch_stream(8, pdl=True)
    assert all(p for _, _, p in log)


def test_streams_are_separate_and_pdl_false_stays_false():
    log = []
    a = kernel(log, "a")
    a.launch_stream(9, pdl=True)
    a.launch_stream(10, pdl=True)   # another stream: its first launch there
    a.launch_stream(11, pdl=False)
    assert [p for _, _, p in log] == [True, True, False]


if __name__ == "__main__":
    test_same_kernel_back_to_back_is_plain()
    test_alternating_kernels_keep_pdl()
    test_streams_are_separate_and_pdl_false_stays_false()
    print("ok")
