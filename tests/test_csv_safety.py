import csv
import io
import unittest

from aitel.csv_safety import safe_csv_row, safe_csv_value


class CsvSafetyTests(unittest.TestCase):
    def test_formula_prefixes_are_neutralized_but_numeric_values_and_plain_text_survive(self):
        for marker in ("=", "+", "-", "@", "\t=", "\r+"):
            value=marker+"SUM(1,2)"
            self.assertEqual(safe_csv_value(value),"'"+value)
        self.assertEqual(safe_csv_value("ordinary label"),"ordinary label")
        self.assertEqual(safe_csv_value(42),42)
        self.assertEqual(safe_csv_value(-42),-42)
        self.assertEqual(safe_csv_value(2.5),2.5)

    def test_csv_helper_does_not_mutate_source_and_csv_cell_is_text(self):
        source={"prompt":"=1+1","score":-1,"label":"ok"}
        safe=safe_csv_row(source)
        output=io.StringIO();writer=csv.DictWriter(output,fieldnames=list(source));writer.writeheader();writer.writerow(safe)
        parsed=next(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(parsed["prompt"],"'=1+1")
        self.assertEqual(parsed["score"],"-1")
        self.assertEqual(parsed["label"],"ok")
        self.assertEqual(source["prompt"],"=1+1")


if __name__=="__main__":unittest.main()
