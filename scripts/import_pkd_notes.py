"""Import objaśnień podklas z arkusza GUS Wyjasnienia_PKD_2025.xls."""
import argparse
import json
import re
from pathlib import Path

import xlrd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://klasyfikacje.stat.gov.pl/static/pkd_25/pdf/Wyjasnienia_PKD_2025.xls"
EXCLUSIONS = re.compile(r"^\s*Podklasa (?:ta )?nie obejmuje\b:?", re.I | re.M)


def parse_rows(rows, codes):
    notes = {}
    current = None
    for symbol, text in rows:
        symbol = str(symbol).strip()
        if symbol:
            current = None
            if re.fullmatch(r"\d{2}\.\d{2}\.[A-Z]", symbol):
                if symbol in notes:
                    raise ValueError(f"Powtórzony kod {symbol}")
                current = symbol
                notes[symbol] = ""
        elif current:
            notes[current] += str(text).strip() + "\n"

    if codes != notes.keys():
        raise ValueError(f"Niezgodność z pkd.json: {sorted(codes ^ notes.keys())}")
    result = {}
    for code, text in notes.items():
        scope, *exclusions = EXCLUSIONS.split(text, maxsplit=1)
        result[code] = {
            "scope": scope.strip(),
            "exclusions": exclusions[0].strip() if exclusions else "",
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xls", type=Path, help=SOURCE)
    args = parser.parse_args()
    sheet = xlrd.open_workbook(str(args.xls)).sheet_by_index(0)
    codes = {p["code"] for p in json.loads((ROOT / "pkd.json").read_text(encoding="utf-8"))}
    notes = parse_rows((sheet.row_values(i, 0, 2) for i in range(sheet.nrows)), codes)
    missing = [code for code, note in notes.items() if not any(note.values())]
    if set(missing) - {"24.54.A"}:
        raise ValueError(f"Brak objaśnień dla kodów {missing}")
    data = {"source": SOURCE, "classification": "PKD 2025", "notes": notes}
    (ROOT / "pkd_notes.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Zaimportowano {len(notes)} kodów. Bez osobnego objaśnienia: {missing}")


if __name__ == "__main__":
    main()
