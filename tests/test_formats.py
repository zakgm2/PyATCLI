"""The format registry (sources/formats.py), step 1: it recognises exactly what dataset.detect_format and detect_format_file recognise."""

import os
import tempfile
import unittest

from PyATCLI.sources import formats
from PyATCLI.sources.dataset import DataFormat, detect_format, detect_format_file

OXYSOFT_TEXT = "Header line\nDatafile sample rate:\t10\nmore\n"
NAMES = {DataFormat.TDT: "TDT", DataFormat.OXYSOFT: "Oxysoft", DataFormat.UNKNOWN: None}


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
                self.assertEqual(formats.detect_folder_format(folder), NAMES[detect_format(folder)])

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
                self.assertEqual(formats.detect_file_format(path), NAMES[detect_format_file(path)])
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


if __name__ == "__main__":
    unittest.main()
