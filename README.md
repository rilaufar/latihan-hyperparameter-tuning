# latihan-hyperparameter-tuning

## 1. Instalasi dan impor

%pip -q install optuna

import random
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import optuna

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
optuna.logging.set_verbosity(optuna.logging.WARNING)

print("TensorFlow:", tf.__version__)
print("Optuna:", optuna.__version__)

## 2. Memuat dataset dan membagi data

digits = load_digits()
X = digits.data.astype("float32")
y = digits.target.astype("int32")

X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.4, random_state=SEED, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, random_state=SEED, stratify=y_tmp
)

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

## 3. Membentuk dan pelatihan model

def build_model(lr, units, dropout):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(64,)),
        tf.keras.layers.Dense(units, activation="relu"),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(units // 2, activation="relu"),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def train_model(lr, units, dropout, batch_size, epochs=40):
    # Seed TensorFlow saja; jangan reset random Python di setiap trial.
    tf.random.set_seed(SEED)
    model = build_model(lr, units, dropout)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=5,
                restore_best_weights=True
            )
        ]
    )
    best_epoch = int(np.argmax(history.history["val_accuracy"]) + 1)
    best_val_acc = float(max(history.history["val_accuracy"]))
    return best_val_acc, model, history, best_epoch

## 4. Latihan 1 — Random Search dengan batch size

random.seed(SEED)
random_results = []
best_random_model = None
best_random_acc = -1

for trial in range(1, 13):
    cfg = {
        "lr": 10 ** random.uniform(-4, -1.5),
        "units": random.choice([32, 64, 128, 256]),
        "dropout": random.uniform(0.0, 0.5),
        "batch_size": random.choice([16, 32, 64]),
    }
    acc, model, history, best_epoch = train_model(**cfg)
    row = {"trial": trial, **cfg, "val_accuracy": acc, "best_epoch": best_epoch}
    random_results.append(row)
    print(f"Trial {trial:02d} | val_acc={acc:.4f} | {cfg}")
    if acc > best_random_acc:
        best_random_acc = acc
        best_random_model = model
        best_random_cfg = cfg.copy()

random_df = pd.DataFrame(random_results).sort_values("val_accuracy", ascending=False)
display(random_df)
print("Konfigurasi terbaik:", best_random_cfg)
print("Best validation accuracy:", round(best_random_acc, 4))

### Test untuk Random Search

random_test_loss, random_test_acc = best_random_model.evaluate(X_test, y_test, verbose=0)
print(f"Random Search test accuracy: {random_test_acc:.4f}")

## 5. Latihan 2 — Grid Search untuk learning rate dan units

lr_grid = [0.0001, 0.001, 0.01]
units_grid = [32, 64, 128, 256]
grid_results = []

for i, lr in enumerate(lr_grid, start=1):
    for units in units_grid:
        cfg = {"lr": lr, "units": units, "dropout": 0.2, "batch_size": 32}
        acc, model, history, best_epoch = train_model(**cfg)
        grid_results.append({
            **cfg, "val_accuracy": acc, "best_epoch": best_epoch
        })
        print(f"Grid {len(grid_results):02d}/12 | lr={lr} | units={units} | val_acc={acc:.4f}")

grid_df = pd.DataFrame(grid_results).sort_values("val_accuracy", ascending=False)
display(grid_df)
best_grid = grid_df.iloc[0].to_dict()
print("Kombinasi terbaik:", best_grid)

## 6. Latihan 3 — Optuna : TPE + Hyperband dibandingkan RandomSampler

N_EPOCHS = 40

def make_objective():
    def objective(trial):
        lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
        units = trial.suggest_int("units", 32, 256, step=32)
        dropout = trial.suggest_float("dropout", 0.0, 0.5)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

        tf.random.set_seed(SEED + trial.number)
        model = build_model(lr, units, dropout)
        best_acc = 0.0

        for epoch in range(N_EPOCHS):
            model.fit(
                X_train, y_train, epochs=1,
                batch_size=batch_size, verbose=0
            )
            val_acc = float(model.evaluate(X_val, y_val, verbose=0)[1])
            best_acc = max(best_acc, val_acc)
            trial.report(val_acc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return best_acc
    return objective


def run_study(sampler, pruner, label):
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner
    )
    start = time.perf_counter()
    study.optimize(make_objective(), n_trials=12)
    elapsed = time.perf_counter() - start
    complete = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    return {
        "label": label, "study": study, "seconds": elapsed,
        "complete": complete, "pruned": pruned,
        "best_val_accuracy": study.best_value,
        "best_params": study.best_params
    }

tpe_hyperband = run_study(
    optuna.samplers.TPESampler(seed=SEED),
    optuna.pruners.HyperbandPruner(),
    "TPE + Hyperband"
)
random_hyperband = run_study(
    optuna.samplers.RandomSampler(seed=SEED),
    optuna.pruners.HyperbandPruner(),
    "RandomSampler + Hyperband"
)

for result in [tpe_hyperband, random_hyperband]:
    print("\\n", result["label"])
    print("Trial selesai:", result["complete"])
    print("Trial dipangkas:", result["pruned"])
    print("Waktu (detik):", round(result["seconds"], 2))
    print("Best validation accuracy:", round(result["best_val_accuracy"], 4))
    print("Best params:", result["best_params"])

## 7. Latihan 4 — Membandingkan Hyperband dengan NopPruner

tpe_no_pruner = run_study(
    optuna.samplers.TPESampler(seed=SEED),
    optuna.pruners.NopPruner(),
    "TPE + NopPruner"
)

comparison = pd.DataFrame([
    {k: r[k] for k in ["label", "seconds", "complete", "pruned", "best_val_accuracy"]}
    for r in [tpe_hyperband, tpe_no_pruner, random_hyperband]
])
display(comparison)

## 8. Visualisasi perbandingan hasil

plt.figure(figsize=(9, 5))
plt.bar(comparison["label"], comparison["best_val_accuracy"])
plt.ylabel("Best validation accuracy")
plt.title("Perbandingan Best Validation Accuracy")
plt.ylim(0, 1.05)
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))
plt.bar(comparison["label"], comparison["seconds"])
plt.ylabel("Waktu eksekusi (detik)")
plt.title("Perbandingan Waktu Eksekusi")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.show()

## 9. Evaluasi model - Tes set Optuna 

best_params = tpe_hyperband["best_params"]
X_train_val = np.concatenate([X_train, X_val])
y_train_val = np.concatenate([y_train, y_val])

tf.random.set_seed(SEED)
final_model = build_model(
    best_params["lr"], best_params["units"], best_params["dropout"]
)
final_model.fit(
    X_train_val, y_train_val,
    epochs=N_EPOCHS,
    batch_size=best_params["batch_size"],
    verbose=0
)
final_test_loss, final_test_acc = final_model.evaluate(X_test, y_test, verbose=0)
print(f"Optuna TPE + Hyperband test accuracy: {final_test_acc:.4f}")

## 10. Save hasil eksperimen

random_df.to_csv("random_search_batch_size_results.csv", index=False)
grid_df.to_csv("grid_search_results.csv", index=False)
comparison.to_csv("optuna_comparison_results.csv", index=False)

print("File CSV hasil eksperimen berhasil disimpan.")

## 11. Analisis dan kesimpulan

Berdasarkan seluruh eksperimen hyperparameter tuning yang telah dilakukan, dapat disimpulkan bahwa pemilihan hyperparameter memiliki pengaruh terhadap performa model Deep Learning.

Random Search dengan penambahan batch size menghasilkan validation accuracy terbaik sebesar 98.61%, sedangkan Grid Search memperoleh 98.05%. Pada eksperimen Optuna, RandomSampler dengan Hyperband menghasilkan validation accuracy sebesar 98.89%, sedikit lebih tinggi dibandingkan TPE dengan Hyperband sebesar 98.33%.

Penggunaan Hyperband juga terbukti membantu mengurangi waktu komputasi melalui mekanisme pruning. Hal ini terlihat dari waktu eksekusi TPE dengan Hyperband yang lebih singkat dibandingkan TPE dengan NopPruner.

Secara keseluruhan, proses hyperparameter tuning membantu menemukan konfigurasi model yang lebih optimal dan memberikan pemahaman mengenai pengaruh learning rate, jumlah units, dropout, batch size, sampler, dan pruner terhadap performa model.
