"""Checks of build.py's fused-size option that run without CUDA."""
import argparse
import importlib.util
from pathlib import Path
import re
import unittest

CUDA = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('build', CUDA / 'build.py')
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


class FusedSizes(unittest.TestCase):
    def test_layouts(self):
        # Good-Thomas layouts first, then Cooley-Tukey.
        expected = {28: 4, 44: 4, 30: 2, 56: 8, 72: 8, 16: 4, 48: 4, 64: 8, 80: 8, 128: 8}
        for n, lanes in expected.items():
            self.assertEqual(build.fused_lanes(n), lanes, n)
        for n in (2, 34, 38, 42, 50, 130, 27):
            self.assertEqual(build.fused_lanes(n), 0, n)

    def test_option(self):
        self.assertEqual(build.fused_sizes('80,72,80'), [72, 80])
        for text in ('34', '72,x', '130'):
            with self.assertRaises(argparse.ArgumentTypeError):
                build.fused_sizes(text)

    def test_default_list_is_buildable(self):
        source = (CUDA / 'sky_gpu.cu').read_text()
        default = re.search(r'#else\n#define SKY3D_FUSED_SIZES ([\d,]+)', source).group(1)
        self.assertTrue(all(build.fused_lanes(int(n)) for n in default.split(',')))


if __name__ == '__main__':
    unittest.main()
