"""Checkpoint loading and inference for the PPG baPWV model."""
import torch
from model import PPGPWVModel
from data import Preprocessor


def save_checkpoint(path, model, preprocessor, *, target_name="baPWV", metadata=None):
    torch.save(dict(format_version=1, architecture="H_GAM_CNNTCN_CA",
                    target_name=target_name, target_unit="cm/s",
                    waveform_dropout=model.waveform_dropout,
                    model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    preprocessing=preprocessor.state_dict(), metadata=metadata or {}), path)


def load_checkpoint(path, device="cpu"):
    # Only load checkpoints from a trusted source (torch serialization).
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format_version") != 1 or ck.get("architecture") != "H_GAM_CNNTCN_CA":
        raise ValueError("Incompatible checkpoint format or architecture")
    pre = Preprocessor(**ck["preprocessing"])
    model = PPGPWVModel(torch.tensor(pre.knots), ck["waveform_dropout"])
    model.load_state_dict(ck["model_state"], strict=True)
    if not torch.equal(model.h.knots.cpu(), torch.tensor(pre.knots, dtype=torch.float32)):
        raise ValueError("Checkpoint knots do not match preprocessing metadata")
    model.to(device).eval()
    return model, pre, {"target_name": ck["target_name"], "target_unit": ck["target_unit"],
                        **ck.get("metadata", {})}


def predict_records(model, preprocessor, records, batch_size=8):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    records = list(records)
    device = next(model.parameters()).device
    training = model.training
    model.eval()
    values = []
    try:
        with torch.no_grad():
            for i in range(0, len(records), batch_size):
                batch = preprocessor.batch(records[i:i+batch_size], device)
                values.extend(preprocessor.decode(model(batch)).cpu().tolist())
    finally:
        model.train(training)
    return values
