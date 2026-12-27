"""Create a self-contained offline HTML demo using recorded test trajectories."""
import argparse
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs",type=Path,nargs="+",default=[Path("runs/C12-R3-continual"),Path("runs/C12-R4-signed")])
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--allow-partial",action="store_true")
    args=ap.parse_args()
    data=[]
    for root in args.runs:
        for path in sorted(root.glob("*/metrics.json")):
            meta=json.loads((path.parent/"metadata.json").read_text())
            if meta["status"]!="ok":
                continue
            row=json.loads(path.read_text())
            if len(row["phases"])!=6 and not args.allow_partial:
                continue
            row["round"]="R4" if "balanced_signed" in row["phases"][0]["methods"] else "R3"
            # Keep all held-out outcome bits and fixed first-episode trajectories.
            # The demo never reuses calibration, proposal or training scenarios.
            for p in row["phases"]:
                for value in p["methods"].values():
                    value.pop("updates",None)
            data.append(row)
    if not data:raise ValueError("No completed run available")
    template=Path(__file__).with_name("critical_demo_template.html").read_text(encoding="utf-8")
    payload=json.dumps(data,separators=(",",":"),ensure_ascii=False,allow_nan=False).replace("</","<\\/")
    assert template.count("__DATA__")==1
    args.out.write_text(template.replace("__DATA__",payload),encoding="utf-8")
    print("Demo has",len(data),"completed seed trajectories")


if __name__=="__main__":
    main()
