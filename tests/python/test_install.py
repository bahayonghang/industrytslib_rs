"""只从安装产物导入，不能把源码目录当作安装结果。"""

import importlib.metadata
import sys
import unittest
from pathlib import Path


class InstalledWheel(unittest.TestCase):
    def test_cpu_capabilities_and_distribution(self):
        import industrytslib_rs as its

        distribution = importlib.metadata.distribution('industrytslib-rs')
        package = Path(its.__file__).resolve().parent
        self.assertEqual(package, distribution.locate_file('industrytslib_rs').resolve())
        self.assertTrue(package.is_relative_to(Path(sys.prefix).resolve()))
        self.assertEqual(Path(its._native.__file__).resolve().parent, package)
        self.assertEqual(its.capabilities(), {'version': distribution.version,
                                              'features': ['cpu'], 'devices': ['cpu']})
        self.assertIn('py.typed', {p.name for p in distribution.files})
        self.assertTrue((package / '__init__.pyi').is_file())
        self.assertNotIn('industrytslib', sys.modules)
