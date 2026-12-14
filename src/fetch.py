"""Download SF Controller vendor payment vouchers (DataSF n9pm-xkyq, PDDL public domain)."""
import sys, time, urllib.parse, subprocess, pathlib

BASE = "https://data.sf.gov/resource/n9pm-xkyq.csv"
COLS = ("fiscal_year,department_code,program_code,fund_code,character_code,object_code,"
        "sub_object_code,sub_object,purchase_order,vendor,vouchers_paid,voucher")
PAGE = 100000

def fetch_year(fy: int, out: pathlib.Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, offset = 0, 0
    with open(out, "w") as f:
        while True:
            q = urllib.parse.urlencode({"$select": COLS, "$where": f"fiscal_year='{fy}'",
                                        "$order": ":id", "$limit": PAGE, "$offset": offset})
            for attempt in range(5):
                r = subprocess.run(["curl", "-sfL", "-m", "300", f"{BASE}?{q}"], capture_output=True, text=True)
                if r.returncode == 0:
                    txt = r.stdout
                    break
                print("retry", r.returncode, file=sys.stderr); time.sleep(5 * (attempt + 1))
            else:
                raise RuntimeError("download failed")
            lines = txt.splitlines(keepends=True)
            body = lines[1:] if offset else lines
            f.writelines(body)
            n = len(lines) - 1
            rows += n; offset += PAGE
            print(fy, rows, file=sys.stderr)
            if n < PAGE:
                return rows

if __name__ == "__main__":
    for fy in sys.argv[1:]:
        fetch_year(int(fy), pathlib.Path(__file__).resolve().parents[1] / "data" / f"vouchers_fy{fy}.csv")
