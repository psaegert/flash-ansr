import unittest
import pandas as pd

from simplipy import SimpliPyEngine

from flash_ansr.convert_data import SOOSEParser, FeynmanParser, NguyenParser, FastSRBParser
from flash_ansr import LampleChartonCatalog, get_path


class TestConvertData(unittest.TestCase):
    def test_unparseable_fails_loud_by_default(self):
        # A malformed expression aborts the import (fail-loud) unless skip is opted into.
        df = pd.DataFrame({'eq': ['x_1 +', 'x_1']})  # 'x_1 +' -> ValueError: missing operand
        parser = SOOSEParser()
        with self.assertRaises((ValueError, TypeError)):
            parser.parse_data(
                test_set_df=df,
                simplipy_engine=SimpliPyEngine.load('acj-4-llm_0.15', install=True),
                base_catalog=LampleChartonCatalog.from_config(get_path('configs', 'test', 'catalog_test.yaml')))

    def test_unparseable_skipped_when_opted_in(self):
        # skip_unparseable=True counts + skips the malformed row and imports the rest.
        df = pd.DataFrame({'eq': ['x_1 +', 'x_1']})
        parser = SOOSEParser()
        catalog = parser.parse_data(
            test_set_df=df,
            simplipy_engine=SimpliPyEngine.load('acj-4-llm_0.15', install=True),
            base_catalog=LampleChartonCatalog.from_config(get_path('configs', 'test', 'catalog_test.yaml')),
            skip_unparseable=True)
        self.assertIsInstance(catalog, LampleChartonCatalog)
        self.assertEqual(len(catalog.skeletons), 1)  # only the valid 'x_1' imported

    def test_import_test_data_soose(self):
        df = pd.DataFrame({
            'eq': [
                '-x_2 + log(x_1 - x_2**4)',
                'cos(x_2*tan(x_1**2 - x_2))']
        })

        parser = SOOSEParser()

        catalog = parser.parse_data(
            test_set_df=df,
            simplipy_engine=SimpliPyEngine.load('acj-4-llm_0.15', install=True),
            base_catalog=LampleChartonCatalog.from_config(get_path('configs', 'test', 'catalog_test.yaml')))

        self.assertIsInstance(catalog, LampleChartonCatalog)

    def test_import_test_data_feynman(self):
        df = pd.DataFrame({
            'Formula': [
                '-x_2 + log(x_1 - x_2**4)',
                'cos(x_2*tan(x_1**2 - x_2))'],
            '# variables': [2, 2],
        })

        parser = FeynmanParser()

        catalog = parser.parse_data(
            test_set_df=df,
            simplipy_engine=SimpliPyEngine.load('acj-4-llm_0.15', install=True),
            base_catalog=LampleChartonCatalog.from_config(get_path('configs', 'test', 'catalog_test.yaml')))

        self.assertIsInstance(catalog, LampleChartonCatalog)

    def test_import_test_data_nguyen(self):
        df = pd.DataFrame({
            'Equation': [
                '-x_2 + log(x_1 - x_2**4)',
                'cos(x_2*tan(x_1**2 - x_2))']
        })

        parser = NguyenParser()

        catalog = parser.parse_data(
            test_set_df=df,
            simplipy_engine=SimpliPyEngine.load('acj-4-llm_0.15', install=True),
            base_catalog=LampleChartonCatalog.from_config(get_path('configs', 'test', 'catalog_test.yaml')))

        self.assertIsInstance(catalog, LampleChartonCatalog)

    def test_import_test_data_fastsrb_handles_missing_prepared(self):
        # A None / empty 'prepared' cell must be counted as missing and skipped, not crash: the
        # '^'->'**' replace now runs AFTER the None/empty check (previously it ran first -> AttributeError).
        df = pd.DataFrame({'prepared': ['v1 * v2', None, '', 'sin(v1)']})

        parser = FastSRBParser()

        catalog = parser.parse_data(
            test_set_df=df,
            simplipy_engine=SimpliPyEngine.load('acj-4-llm_0.15', install=True),
            base_catalog=LampleChartonCatalog.from_config(get_path('configs', 'test', 'catalog_test.yaml')))

        self.assertIsInstance(catalog, LampleChartonCatalog)
        # Only the two non-empty expressions are imported; None and '' are skipped without error.
        self.assertEqual(len(catalog.skeletons), 2)

    def test_import_test_data_fastsrb(self):
        df = pd.DataFrame({
            'prepared': [
                'v1 * v2 * v3',
                'sin(v1) / (v2 + v3)'
            ]
        })

        parser = FastSRBParser()

        catalog = parser.parse_data(
            test_set_df=df,
            simplipy_engine=SimpliPyEngine.load('acj-4-llm_0.15', install=True),
            base_catalog=LampleChartonCatalog.from_config(get_path('configs', 'test', 'catalog_test.yaml')))

        self.assertIsInstance(catalog, LampleChartonCatalog)
