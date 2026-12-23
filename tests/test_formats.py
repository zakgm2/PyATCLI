"""The format registry (sources/formats.py): it recognises exactly what the detection code that came before it recognised.

`legacy_detect_format` and `legacy_detect_format_file` below are frozen copies of dataset.detect_format and detect_format_file as they were before
they were made to read the registry (as tests/legacy_pipeline.py is for the pipeline). Both the registry and the functions in dataset.py are
compared with them."""

import os
import tempfile
import unittest

from unittest import mock

from PyATCLI.sources import formats
from PyATCLI.sources.dataset import DataFormat, Dataset, detect_format, detect_format_file
from PyATCLI.sources.load import load_dataset, load_dataset_file

OXYSOFT_TEXT = "Header line\nDatafile sample rate:\t10\nmore\n"
NAMES = {DataFormat.TDT: "TDT", DataFormat.OXYSOFT: "Oxysoft", DataFormat.UNKNOWN: None}

_TDT_EXTENSIONS = {'.tbk', '.tdx', '.tev', '.tsq', '.sev'}
_OXYSOFT_HEADER_MARKER = 'Datafile sample rate'


def legacy_detect_format(folder_path):
    entries = os.listdir(folder_path)
    extensions = {os.path.splitext(e)[1].lower() for e in entries}
    if extensions & _TDT_EXTENSIONS:
        return DataFormat.TDT
    for fname in [e for e in entries if e.lower().endswith('.txt')]:
        try:
            with open(os.path.join(folder_path, fname), 'r', encoding='utf-8', errors='replace') as fh:
                for _ in range(30):
                    if _OXYSOFT_HEADER_MARKER in fh.readline():
                        return DataFormat.OXYSOFT
        except OSError:
            continue
    return DataFormat.UNKNOWN


def legacy_detect_format_file(file_path):
    if not file_path.lower().endswith('.txt'):
        return DataFormat.UNKNOWN
    try:
        with open(file_path, 'r', encoding='utf-8', errors='replace') as fh:
            for _ in range(30):
                if _OXYSOFT_HEADER_MARKER in fh.readline():
                    return DataFormat.OXYSOFT
    except OSError:
        pass
    return DataFormat.UNKNOWN


def _write(folder, name, text=""):
    path = os.path.join(folder, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


class FormatRegistryParity(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def _folder(self, name, files):
        folder = os.path.join(self.root, name)
        os.mkdir(folder)
        for fname, text in files.items():
            _write(folder, fname, text)
        return folder

    def test_folders_are_recognised_as_before(self):
        cases = {
            "tdt": self._folder("tdt", {"Block-1.Tbk": "", "Block-1.tev": "", "Block-1.tsq": ""}),
            "tdt_sev": self._folder("tdt_sev", {"data.sev": ""}),
            "oxysoft": self._folder("oxysoft", {"a.txt": OXYSOFT_TEXT}),
            "oxysoft_second_file": self._folder("oxysoft_second_file", {"a.txt": "nothing here\n", "b.TXT": OXYSOFT_TEXT}),
            "csv": self._folder("csv", {"table.csv": "a,b\n1,2\n"}),
            "other_text": self._folder("other_text", {"notes.txt": "just notes\n"}),
            "empty": self._folder("empty", {}),
            "both": self._folder("both", {"Block-1.tev": "", "a.txt": OXYSOFT_TEXT}),
        }
        for label, folder in cases.items():
            with self.subTest(label):
                expected = legacy_detect_format(folder)
                self.assertEqual(formats.detect_folder_format(folder), NAMES[expected])
                self.assertIs(detect_format(folder), expected)

    def test_the_expected_answers(self):
        # the parity above would also pass if both sides were wrong the same way: pin the answers that matter
        self.assertEqual(formats.detect_folder_format(self._folder("t", {"x.tev": ""})), "TDT")
        self.assertEqual(formats.detect_folder_format(self._folder("o", {"x.txt": OXYSOFT_TEXT})), "Oxysoft")
        self.assertEqual(formats.detect_folder_format(self._folder("b", {"x.tev": "", "y.txt": OXYSOFT_TEXT})), "TDT")
        self.assertIsNone(formats.detect_folder_format(self._folder("e", {})))

    def test_files_are_recognised_as_before(self):
        folder = self._folder("files", {})
        cases = {
            "oxysoft": _write(folder, "a.txt", OXYSOFT_TEXT),
            "oxysoft_upper": _write(folder, "b.TXT", OXYSOFT_TEXT),
            "other_text": _write(folder, "c.txt", "just notes\n"),
            "csv": _write(folder, "d.csv", OXYSOFT_TEXT),
            "tev": _write(folder, "e.tev", ""),
            "missing": os.path.join(folder, "nothing.txt"),
        }
        for label, path in cases.items():
            with self.subTest(label):
                expected = legacy_detect_format_file(path)
                self.assertEqual(formats.detect_file_format(path), NAMES[expected])
                self.assertIs(detect_format_file(path), expected)
        self.assertEqual(formats.detect_file_format(cases["oxysoft"]), "Oxysoft")

    def test_detection_order_and_wire_kinds(self):
        self.assertEqual([f.name for f in formats.registered()], ["TDT", "Oxysoft"])
        self.assertEqual({f.name: f.wire_kind for f in formats.registered()}, {"TDT": "tdt", "Oxysoft": "oxysoft"})
        self.assertIsNone(formats.get("TDT").detect_file)         # a TDT block is a folder only
        self.assertIsNotNone(formats.get("Oxysoft").read_file)

    def test_an_unknown_name_is_refused_in_words(self):
        with self.assertRaisesRegex(ValueError, "Unknown data format 'Nope'.*TDT, Oxysoft"):
            formats.get("Nope")

    def test_declaring_a_format_again_replaces_it(self):
        before = dict(formats.FORMATS)
        self.addCleanup(lambda: (formats.FORMATS.clear(), formats.FORMATS.update(before)))
        formats.register_format("Oxysoft", "oxysoft", 20, lambda p: False, lambda *a, **k: None)
        self.assertEqual(len(formats.FORMATS), 2)
        self.assertIsNone(formats.get("Oxysoft").detect_file)

    def test_a_file_form_needs_both_halves(self):
        with self.assertRaises(ValueError):
            formats.register_format("Half", "half", 99, lambda p: False, lambda *a: None, detect_file=lambda p: False)
        self.assertNotIn("Half", formats.FORMATS)


class LoadingThroughTheRegistry(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_name = self._tmp.name
        before = dict(formats.FORMATS)
        self.addCleanup(lambda: (formats.FORMATS.clear(), formats.FORMATS.update(before)))

    def test_a_folder_nothing_recognises_is_refused_in_words(self):
        with self.assertRaisesRegex(ValueError, "Could not identify a supported data format in"):
            load_dataset(self._tmp.name)
        with self.assertRaisesRegex(ValueError, "Could not identify a supported data format in"):
            load_dataset(self._tmp.name, fmt=DataFormat.UNKNOWN)

    def test_a_file_nothing_recognises_is_refused_in_words(self):
        path = _write(self._tmp.name, "notes.txt", "just notes\n")
        with self.assertRaisesRegex(ValueError, "Unrecognised file format"):
            load_dataset_file(path)

    def test_an_unknown_format_name_is_refused_in_words(self):
        with self.assertRaisesRegex(ValueError, "Unknown data format 'Nope'"):
            load_dataset(self._tmp.name, fmt="Nope")

    def test_one_declaration_is_all_a_new_format_needs(self):
        """The point of the registry: a format declared with one register_format call is found and loaded by load_dataset and load_dataset_file."""
        seen = {}

        def read_folder(path, name, progress=None, **options):
            seen["folder"] = (path, name, options)
            return Dataset(source_format="Fake", folder_path=path, folder_name=name)

        def read_file(path, progress=None, **options):
            seen["file"] = path
            return Dataset(source_format="Fake", folder_path=os.path.dirname(path), folder_name="f")

        formats.register_format("Fake", "fake", 5, lambda p: os.path.exists(os.path.join(p, "fake.marker")), read_folder,
                                lambda p: p.endswith(".fake"), read_file)
        folder = os.path.join(self._tmp.name, "rec")
        os.mkdir(folder)
        _write(folder, "fake.marker")
        self.assertEqual(load_dataset(folder).source_format, "Fake")
        self.assertEqual(seen["folder"], (folder, "rec", {"regression_method": "ols"}))
        self.assertEqual(load_dataset(folder, fmt="Fake").source_format, "Fake")
        path = _write(self._tmp.name, "x.fake")
        self.assertEqual(load_dataset_file(path).source_format, "Fake")
        self.assertEqual(seen["file"], path)

    def test_a_format_declared_later_has_no_enum_member_but_loads_by_path_or_name(self):
        """DataFormat is frozen at TDT, OXYSOFT and UNKNOWN: the old two-step use (detect_format, then load_dataset with it) cannot reach a new
        format, and says so by refusing; load_dataset(path) and load_dataset(path, "Name") do."""
        formats.register_format("Fake", "fake", 5, lambda p: os.path.exists(os.path.join(p, "fake.marker")),
                                lambda path, name, progress=None, **o: Dataset(source_format="Fake", folder_path=path, folder_name=name))
        folder = os.path.join(self.tmp_name, "rec")
        os.mkdir(folder)
        _write(folder, "fake.marker")
        self.assertIs(detect_format(folder), DataFormat.UNKNOWN)
        with self.assertRaisesRegex(ValueError, "Could not identify a supported data format in"):
            load_dataset(folder, detect_format(folder))
        self.assertEqual(load_dataset(folder).source_format, "Fake")
        self.assertEqual(load_dataset(folder, "Fake").source_format, "Fake")

    def test_an_oxysoft_folder_loads_without_the_tdt_option(self):
        """regression_method is TDT's; an Oxysoft load given it (as load_dataset always passed it) must not choke."""
        folder = os.path.join(self._tmp.name, "ox")
        os.mkdir(folder)
        with mock.patch("PyATCLI.sources.load.load_oxysoft", return_value="loaded") as reader:
            self.assertEqual(load_dataset(folder, fmt=DataFormat.OXYSOFT, regression_method="huber"), "loaded")
        reader.assert_called_once_with(folder, "ox", progress=None)


if __name__ == "__main__":
    unittest.main()
