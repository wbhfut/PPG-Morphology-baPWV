import argparse
import json
from data import load_record
from io_utils import load_checkpoint, predict_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estimate baPWV from preprocessed PPG")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, nargs="+", help="Prepared NPZ records")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model, pre, meta = load_checkpoint(args.checkpoint, args.device)
    values = predict_records(model, pre, [load_record(p) for p in args.input])
    print(json.dumps(dict(target=meta["target_name"], unit="cm/s",
                          predictions=[dict(input=p, prediction_cm_s=y)
                                       for p, y in zip(args.input, values)]), ensure_ascii=False, indent=2))
