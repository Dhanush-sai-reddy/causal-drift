from pathlib import Path
import pandas as pd
import numpy as np
from causaltwin.src import load, model as model_mod
from causaltwin.src.oracle import expert_dag

DATA = Path('causaltwin/data/causrca')
subsystem = 'hydraulics'
labels = load.subsystem_nodes(subsystem)
target = 'Hyd_A_700202'

all_runs = sorted((DATA / 'dig_twin' / 'exp_hydraulics').rglob('faultDataset_*.csv'))
fired_runs = []
nonfired_runs = []
for run_csv in all_runs:
    run_df = pd.read_csv(run_csv)
    sub = run_df[run_df['node'] == target]
    fired = (not sub.empty) and (sub['value'].astype(str).str.lower() == 'true').any()
    if fired:
        fired_runs.append(run_csv)
    else:
        nonfired_runs.append(run_csv)

rng = np.random.default_rng(0)
perm_fired = rng.permutation(len(fired_runs))
perm_nonfired = rng.permutation(len(nonfired_runs))
n_train_fired = max(1, int(0.7 * len(fired_runs)))
n_train_nonfired = max(1, int(0.7 * len(nonfired_runs)))
train_runs = [fired_runs[i] for i in perm_fired[:n_train_fired]] + [nonfired_runs[i] for i in perm_nonfired[:n_train_nonfired]]
test_runs = [fired_runs[i] for i in perm_fired[n_train_fired:]] + [nonfired_runs[i] for i in perm_nonfired[n_train_nonfired:]]

print(f'Train runs: {len(train_runs)}, Test runs: {len(test_runs)}')

# Build train data
train_frames = []
for run_csv in train_runs:
    df = pd.read_csv(run_csv)
    df = df[df['node'].isin(labels)]
    if df.empty:
        continue
    df_wide = df.pivot_table(index='time_s', columns='node', values='value', aggfunc='last')
    df_wide = df_wide.reindex(columns=labels).fillna(0.0)
    train_frames.append(df_wide)
train_dig = pd.concat(train_frames, ignore_index=True) if train_frames else pd.DataFrame(columns=labels)

sim = model_mod.DiscreteBNSimulator(target='failure', seed=0)
sim.controllable = set(labels)
if not train_dig.empty:
    sim.fit(train_dig, expert_dag(subsystem))
else:
    sim.fit(train, expert_dag(subsystem))
sim.target = target

# Evaluate on test runs
predicted = []
actual = []
mapping = []

for run_csv in test_runs:
    run_df = load.load_recording(run_csv, subsystem_nodes=labels)
    if run_df.empty:
        print(f'{run_csv.name}: run_df.empty=True, skipping')
        continue
    run_vals = {}
    for mv in labels:
        if mv in run_df.columns:
            vals = run_df[mv].dropna()
            if vals.empty:
                continue
            run_vals[mv] = float(vals.iloc[-1])
    if not run_vals:
        print(f'{run_csv.name}: run_vals empty, skipping')
        continue
    run_df_raw = pd.read_csv(run_csv)
    fired_sub = run_df_raw[run_df_raw['node'] == target]
    fired = int(not fired_sub.empty and (fired_sub['value'].astype(str).str.lower() == 'true').any())
    try:
        p = sim.p_fail(interventions=run_vals, evidence=None)
    except Exception as e:
        print(f'{run_csv.name}: p_fail raised {type(e).__name__}: {e}')
        p = float('nan')
    predicted.append(p)
    actual.append(fired)
    mapping.append({'run': run_csv.name, 'interventions': run_vals, 'alarm_fired': fired, 'p_pred': p})
    print(f'{run_csv.name}: run_vals={list(run_vals.keys())}, fired={fired}, p={p:.4f}')

print(f'\nTotal mappings: {len(mapping)}')
print(f'Actual values: {actual}')
print(f'Predicted values: {[round(p, 4) for p in predicted]}')