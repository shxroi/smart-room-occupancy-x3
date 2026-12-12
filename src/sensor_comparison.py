"""Matched, independently stored before/after sensor-characteristic experiments."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import tensorflow as tf

from .config import DATA_PATH, DEFAULT_HP, GA_OBJECTIVE_TRIALS, GA_PARAMS, ROOT_DIR, get_experiment_config
from .ga_selector import _sensor_profiles, run_ga_experiments
from .preprocessing import load_dataset, prepare_data_bundle, valid_window_ends
from .rnn_model import evaluate_on_test, train_eval_rnn
from .sensor_characteristics import characterize_sensors, fitness_components, modality_masks


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def summarize_runs(runs: list[dict], baseline: list[dict] | None = None) -> dict:
    """Aggregate identical seeds; deltas are paired, never chosen using test scores."""
    if not runs or len({r['seed'] for r in runs}) != len(runs):
        raise ValueError('Expected a nonempty list of unique seeds.')
    metrics = ('accuracy', 'precision', 'recall', 'f1_macro', 'mae_exp')
    out = {'runs': runs}
    for metric in metrics:
        values = [r['metrics'][metric] for r in runs]
        out[metric] = float(np.mean(values))
        out[metric + '_std'] = float(np.std(values))
    if baseline is not None:
        reference = {r['seed']: r for r in baseline}
        if set(reference) != {r['seed'] for r in runs}:
            raise ValueError('Paired comparison requires exactly the same seeds.')
        delta = [r['metrics']['f1_macro'] - reference[r['seed']]['metrics']['f1_macro'] for r in runs]
        out['paired_delta_f1'] = delta
        out['delta_f1'] = float(np.mean(delta))
        out['delta_f1_std'] = float(np.std(delta))
    return out


def run_sensor_comparison(output: Path, cache_dir: Path, *, fast: bool = False) -> dict:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    config = get_experiment_config(fast_mode=fast)
    deployed_path = ROOT_DIR/'artifacts/results.json'
    deployed = json.loads(deployed_path.read_text())
    df, features, _ = load_dataset()
    bundle = prepare_data_bundle(df, features)
    # Use the deployed evaluation's longest history, while fixing the RNN to DEFAULT_HP for every new trial.
    shared_length = max(int(DEFAULT_HP['seq_len']), int(deployed['final_hp']['seq_len']),
                        int(deployed['pso_all_summary']['best_hp']['seq_len']))
    ends = valid_window_ends(bundle['sid_te'], shared_length)
    endpoints = bundle['te_df'].iloc[ends]['datetime'].astype(str).tolist()
    sources = {name:file_hash(ROOT_DIR/'src'/name) for name in (
        'config.py','ga_selector.py','preprocessing.py','rnn_model.py','sensor_characteristics.py','sensor_comparison.py')}
    protocol = {
        'budget': 'fast' if fast else 'full', 'ga_config':config['ga_cfg'],
        'final_epochs':config['final_epochs'], 'seeds':config['final_seeds'],
        'rnn_hp':DEFAULT_HP, 'ga_seeds':[100+i for i in range(config['ga_cfg']['runs'])],
        'validation_training_seed':42, 'n_blocks':bundle['n_blocks'],
        'test_samples':len(ends), 'test_history_requirement':shared_length,
        'test_endpoint_sha256':hashlib.sha256('\n'.join(endpoints).encode()).hexdigest(),
        'data_sha256':file_hash(DATA_PATH), 'deployed_results_sha256':file_hash(deployed_path),
        'source_sha256':sources,
        'versions':{'python':platform.python_version(),'tensorflow':tf.__version__,
                    'numpy':np.__version__,'sklearn':sklearn.__version__},
        'tensorflow_threads':{'intra':tf.config.threading.get_intra_op_parallelism_threads(),
                              'inter':tf.config.threading.get_inter_op_parallelism_threads()},
        'selection':'Revised objective selected by unpenalized validation Macro-F1, then fewer channels, then trial order; test is reporting only.',
        'scope':'Fixed baseline RNN for every condition; no PSO retuning or deployment replacement.',
    }
    fingerprint=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    work=cache_dir/fingerprint
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/'protocol.json',protocol)
    print(f"Matched {protocol['budget']} comparison: {len(ends)} test windows, seeds={protocol['seeds']}",flush=True)
    print(f'Checkpoint cache: {work}',flush=True)
    characteristics=characterize_sensors(bundle)
    profiles=_sensor_profiles(bundle)
    legacy_scores=np.array([profiles[f]['score'] for f in features])
    relevance=np.asarray(characteristics['scores'])
    redundancy=np.asarray(characteristics['redundancy'])
    cache_hits=0

    def validation(mask):
        nonlocal cache_hits
        key=''.join(map(str,map(int,mask)))
        path=work/'validation'/f'{key}.json'
        if path.exists():
            return json.loads(path.read_text())['val_f1']
        val,model,_=train_eval_rnn(bundle,mask,DEFAULT_HP,config['ga_cfg']['epochs'],seed=42)
        del model
        write_json(path,{'mask':list(map(int,mask)),'val_f1':val})
        cache_hits+=1
        if cache_hits%5==0:
            print(f'  Validation masks trained: {cache_hits}; latest F1={val:.4f}',flush=True)
        return val

    old_params={**GA_PARAMS, 'lam':float(deployed['ga_params']['lam']),
                'beta':float(deployed['ga_params'].get('beta',0)), 'gamma':0.0, 'objective':'legacy'}
    trials=[('Before: legacy sensor score',old_params,legacy_scores,None)]
    for beta,gamma in GA_OBJECTIVE_TRIALS:
        trials.append((f'After: MI beta={beta:g}, gamma={gamma:g}',
                       {**old_params,'beta':beta,'gamma':gamma,'objective':'heterogeneous'},relevance,redundancy))
    searches=[]
    for index,(name,params,scores,overlap) in enumerate(trials):
        print(f'GA objective {index+1}/{len(trials)}: {name}',flush=True)
        path=work/f'ga_{index}.json'
        if path.exists():
            result=json.loads(path.read_text())
        else:
            result=run_ga_experiments(bundle,config['ga_cfg'],params,validation_f1=validation,
                                      sensor_scores=scores,redundancy=overlap)
            write_json(path,result)
        mask=tuple(result['best_chromosome'])
        searches.append({'variant':name,'params':params,'summary':result,
                         'validation_f1':validation(mask),
                         'fitness_components':fitness_components(mask,validation(mask),params,scores,overlap)})
    # Freeze the selection before any test evaluation.
    chosen=max(range(1,len(searches)),key=lambda i:(searches[i]['validation_f1'],
               -len(searches[i]['summary']['selected_features']),-i))
    write_json(work/'selection.json',{'selected_index':chosen,'searches':searches})
    print(f"Validation selected: {searches[chosen]['variant']}",flush=True)
    conditions=[('All channels',np.ones(len(features),dtype=int)),
                ('Before: legacy sensor score',np.asarray(searches[0]['summary']['best_chromosome'])),
                ('After: sensor characteristics',np.asarray(searches[chosen]['summary']['best_chromosome']))]
    for modality,mask in modality_masks(features).items():
        conditions.extend([(f'Only {modality}',mask),(f'Without {modality}',1-mask)])
    evaluation={}
    for ci,(name,mask) in enumerate(conditions):
        print(f'Final condition {ci+1}/{len(conditions)}: {name} ({int(mask.sum())} channels)',flush=True)
        runs=[]
        for seed in config['final_seeds']:
            key=''.join(map(str,map(int,mask)))
            path=work/'final'/f'{key}_seed{seed}.json'
            if path.exists():
                run=json.loads(path.read_text())
            else:
                val,model,hist=train_eval_rnn(bundle,mask,DEFAULT_HP,config['final_epochs'],seed=seed,final=True)
                test=evaluate_on_test(model,bundle,mask,DEFAULT_HP,test_ends=ends)
                run={'seed':seed,'validation_f1':val,'epochs_run':len(hist['loss']),
                     'min_validation_loss':min(hist['val_loss']),
                     'metrics':{k:float(test['metrics'][k]) for k in ('accuracy','precision','recall','f1_macro','mae_exp')},
                     'confusion':test['confusion_matrix']}
                write_json(path,run)
                del model,test
            runs.append(run)
            print(f"  Seed {seed}: test Macro-F1={run['metrics']['f1_macro']:.6f}; epochs={run['epochs_run']}",flush=True)
        baseline=evaluation['Before: legacy sensor score']['runs'] if ci==2 else evaluation['All channels']['runs'] if ci>2 else None
        evaluation[name]={'experiment':name,'n_features':int(mask.sum()),
                          'selected_features':[f for f,b in zip(features,mask) if b],
                          **summarize_runs(runs,baseline)}
    result={'schema_version':1,'status':'complete','created_at':datetime.now(timezone.utc).isoformat(),
            'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT_DIR,text=True).strip(),
            'protocol_fingerprint':fingerprint,'protocol':protocol,
            'characteristics':characteristics,'objective_trials':searches,'selected_trial':chosen,
            'comparison':[evaluation[n] for n,_ in conditions[:3]],
            'sensor_experiments':[evaluation[n] for n,_ in conditions[3:]]}
    write_json(output,result)
    print(f'COMPLETE: {output}',flush=True)
    return result
