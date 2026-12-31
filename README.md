# Morphology-guided PPG model for baPWV estimation

The proposed model estimates right-sided brachial–ankle pulse wave velocity (baPWV) from one 200 Hz fingertip PPG channel. Handcrafted pulse descriptors guide the learned waveform representation. The model has 27,349 trainable parameters.

| Path | Contents |
| --- | --- |
| `README.md`, `requirements.txt` | Usage and Python dependencies |
| `preprocessing/preprocessing_core.py`, `preprocessing/preprocess.py` | PPG processing and command-line conversion |
| `model/model.py`, `model/data.py`, `model/io_utils.py`, `model/predict.py` | Model, input preparation, checkpoint loading, and inference |
| `weights/fold_1.pt` through `weights/fold_5.pt` | Trained outer-fold checkpoints |
| `oof_predictions.csv` | Participant-level held-out predictions |

Use Python 3.9 or newer. The study used PyTorch 2.0.1 with CUDA 11.8. The commands below run inference on CPU. Run them from this directory.

```bash
pip install -r requirements.txt
python preprocessing/preprocess.py --input ppg.txt --output record.npz
python model/predict.py --input record.npz --checkpoint weights/fold_1.pt
```

Supply a UTF-8 text file with one numeric PPG sample per line. The preprocessing command writes a QC report alongside the NPZ. The prediction command prints the estimate in cm/s as JSON.

The CSV contains one held-out prediction per participant from five-fold participant-disjoint internal cross-validation. Participant IDs were reassigned after shuffling rows within each fold. Reference, prediction, and residual (prediction minus reference) are in cm/s. Pooled results for 192 participants were MAE 53.31 cm/s, RMSE 77.22 cm/s, Pearson r 0.9341, Spearman rho 0.9481, and R² 0.8696.
