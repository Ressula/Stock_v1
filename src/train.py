"""
LSTM stock return predictor.
Target   : Ref($close, -1) / $close - 1  (next-day return)
Criterion: MSE
Valid set: last 12 months (early-stop + backtest)

All parameters are in config.py.
Run:
    conda activate deep-learning
    python src/train.py
"""

from pathlib import Path
import qlib
from qlib.constant import REG_CN
from qlib.utils import init_instance_by_config
from qlib.workflow import R
from qlib.workflow.record_temp import SignalRecord, PortAnaRecord, SigAnaRecord

from config import (
    QLIB_DIR,
    TRAIN_START, TRAIN_END, VALID_START, VALID_END,
    LOOKBACK, N_FEAT,
    HIDDEN_SIZE, NUM_LAYERS, DROPOUT,
    LR, BATCH_SIZE, N_EPOCHS, EARLY_STOP, LOSS, SEED, GPU,
    TOPK, N_DROP,
)


def _make_features(lookback: int) -> tuple[list[str], list[str]]:
    exprs, names = [], []
    for t in range(lookback):
        exprs += [
            f"Ref($close, {t}) / Ref($close, {t + 1}) - 1",
            f"Ref($open,  {t}) / Ref($close, {t}) - 1",
            f"Ref($high,  {t}) / Ref($close, {t}) - 1",
            f"Ref($low,   {t}) / Ref($close, {t}) - 1",
            f"Ref($vol,   {t}) / (Ref($vol,  {t + 1}) + 1e-12)",
            f"Ref($vwap,  {t}) / Ref($close, {t}) - 1",
        ]
        names += [f"CLOSE{t}", f"OPEN{t}", f"HIGH{t}", f"LOW{t}", f"VOL{t}", f"VWAP{t}"]
    return exprs, names


FEATURE_EXPRS, FEATURE_NAMES = _make_features(LOOKBACK)

DATA_HANDLER_CONFIG = {
    "class": "DataHandlerLP",
    "module_path": "qlib.data.dataset.handler",
    "kwargs": {
        "start_time": TRAIN_START,
        "end_time":   VALID_END,
        "fit_start_time": TRAIN_START,
        "fit_end_time":   TRAIN_END,
        "instruments": "all",
        "data_loader": {
            "class": "QlibDataLoader",
            "module_path": "qlib.data.dataset.loader",
            "kwargs": {
                "config": {
                    "feature": (FEATURE_EXPRS, FEATURE_NAMES),
                    "label":   (["Ref($close, -1) / $close - 1"], ["LABEL0"]),
                },
                "freq": "day",
            },
        },
        "learn_processors": [
            {"class": "DropnaLabel"},
            {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}},
        ],
        "infer_processors": [
            {"class": "ProcessInf", "kwargs": {}},
            {"class": "ZScoreNorm", "kwargs": {}},
            {"class": "Fillna",     "kwargs": {}},
        ],
    },
}

DATASET_CONFIG = {
    "class": "DatasetH",
    "module_path": "qlib.data.dataset",
    "kwargs": {
        "handler": DATA_HANDLER_CONFIG,
        "segments": {
            "train": (TRAIN_START, TRAIN_END),
            "valid": (VALID_START, VALID_END),
            "test":  (VALID_START, VALID_END),
        },
    },
}

MODEL_CONFIG = {
    "class": "LSTM",
    "module_path": "qlib.contrib.model.pytorch_lstm",
    "kwargs": {
        "d_feat":      N_FEAT,
        "hidden_size": HIDDEN_SIZE,
        "num_layers":  NUM_LAYERS,
        "dropout":     DROPOUT,
        "n_epochs":    N_EPOCHS,
        "lr":          LR,
        "metric":      "loss",
        "batch_size":  BATCH_SIZE,
        "early_stop":  EARLY_STOP,
        "loss":        LOSS,
        "optimizer":   "adam",
        "GPU":         GPU,
        "seed":        SEED,
    },
}

PORT_ANALYSIS_CONFIG = {
    "strategy": {
        "class": "TopkDropoutStrategy",
        "module_path": "qlib.contrib.strategy",
        "kwargs": {"signal": "<PRED>", "topk": TOPK, "n_drop": N_DROP},
    },
    "backtest": {
        "start_time": VALID_START,
        "end_time":   VALID_END,
        "account":    100_000_000,
        "benchmark":  "SH000300",
        "exchange_kwargs": {
            "limit_threshold": 0.095,
            "deal_price":      "close",
            "open_cost":       0.0005,
            "close_cost":      0.0015,
            "min_cost":        5,
        },
    },
}


def main():
    qlib.init(provider_uri=str(QLIB_DIR), region=REG_CN)

    model   = init_instance_by_config(MODEL_CONFIG)
    dataset = init_instance_by_config(DATASET_CONFIG)

    with R.start(experiment_name="LSTM_baseline"):
        R.log_params(
            train_start=TRAIN_START, train_end=TRAIN_END,
            valid_start=VALID_START, valid_end=VALID_END,
            lookback=LOOKBACK,       n_feat=N_FEAT,
            hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS,
            dropout=DROPOUT,         lr=LR,
            batch_size=BATCH_SIZE,   n_epochs=N_EPOCHS,
            early_stop=EARLY_STOP,   loss=LOSS,
            topk=TOPK,               n_drop=N_DROP,
        )
        model.fit(dataset)
        recorder = R.get_recorder()
        SignalRecord(model, dataset, recorder).generate()
        SigAnaRecord(recorder).generate()
        PortAnaRecord(recorder, PORT_ANALYSIS_CONFIG).generate()

    print("Done. Results saved to mlruns/.")


if __name__ == "__main__":
    main()
