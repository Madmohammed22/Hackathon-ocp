"""python -m cs_model report | predict"""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cs_model")
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report", help="write the report, model card and figures")
    report.add_argument("--out", default="outputs")
    predict = commands.add_parser("predict", help="predict Cs for one monthly pulp profile")
    predict.add_argument("--client", required=True)
    predict.add_argument("--profile", required=True, help="JSON file: element name -> value")
    args = parser.parse_args(argv)

    from .report import build_report, predict_profile
    try:
        if args.command == "report":
            print(f"Report written to {build_report(Path(args.out)).resolve()}")
        else:
            profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
            result = predict_profile(profile, args.client)
            print(f"Cs {result['cs']:.3f}  (90% interval {result['lo']:.3f} to {result['hi']:.3f})")
            past = result["recent"]
            print(f"Model record for {args.client}, last {past['months']} months: the actual Cs was inside the interval "
                  f"given at the time in {past['held']}, and averaged {past['gap']:+.3f} from the prediction.")
            for warning in result["warnings"]:
                print(f"warning: {warning}")
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
