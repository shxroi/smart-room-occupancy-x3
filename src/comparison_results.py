"""Numerical integrity checks for completed, paired experiment reports."""
import numpy as np


def validate_comparison(result: dict) -> None:
    if result.get('status') != 'complete' or result.get('schema_version') != 1:
        raise ValueError('Expected a complete version-1 comparison.')
    seeds=result['protocol']['seeds']
    if len(seeds)!=len(set(seeds)) or not seeds:
        raise ValueError('Protocol must contain unique seeds.')
    rows=result['comparison']
    if [r['experiment'] for r in rows] != [
        'All channels','Before: legacy sensor score','After: sensor characteristics']:
        raise ValueError('Missing control, before, or after condition.')
    count=result['protocol']['test_samples']
    features=result['characteristics']['features']
    for row in rows+result['sensor_experiments']:
        if row['n_features']!=len(row['selected_features']) or not set(row['selected_features'])<=set(features):
            raise ValueError('Invalid selected channel count or name.')
        runs=row['runs']
        if [r['seed'] for r in runs]!=seeds:
            raise ValueError('Every condition must use the same ordered seeds.')
        for run in runs:
            matrix=np.asarray(run['confusion'],dtype=float)
            if matrix.shape!=(4,4) or matrix.sum()!=count or (matrix<0).any() or (matrix!=matrix.astype(int)).any():
                raise ValueError('Invalid test confusion counts.')
            if not 1<=run['epochs_run']<=result['protocol']['final_epochs']:
                raise ValueError('Invalid training epoch count.')
            if not np.isclose(np.trace(matrix)/count,run['metrics']['accuracy'],rtol=0,atol=1e-10):
                raise ValueError('Accuracy does not match confusion counts.')
            denom=matrix.sum(axis=0)+matrix.sum(axis=1)
            f1=np.divide(2*np.diag(matrix),denom,out=np.zeros(4),where=denom!=0).mean()
            if not np.isclose(f1,run['metrics']['f1_macro'],rtol=0,atol=1e-10):
                raise ValueError('Macro-F1 does not match confusion counts.')
        for key in ('accuracy','precision','recall','f1_macro','mae_exp'):
            values=[r['metrics'][key] for r in runs]
            if not np.all(np.isfinite(values)) or not np.allclose(
                [np.mean(values),np.std(values)],[row[key],row[key+'_std']],rtol=0,atol=1e-10):
                raise ValueError('Invalid aggregate metrics.')
    for row,baseline in [(rows[2],rows[1])]+[(r,rows[0]) for r in result['sensor_experiments']]:
        differences=np.array([r['metrics']['f1_macro'] for r in row['runs']])-np.array([
            r['metrics']['f1_macro'] for r in baseline['runs']])
        if not np.allclose(differences,row['paired_delta_f1'],rtol=0,atol=1e-10) or not np.allclose(
            [differences.mean(),differences.std()],[row['delta_f1'],row['delta_f1_std']],rtol=0,atol=1e-10):
            raise ValueError('Paired delta uses the wrong baseline or seed pairing.')
    trials=result['objective_trials']
    chosen=max(range(1,len(trials)),key=lambda i:(trials[i]['validation_f1'],
               -len(trials[i]['summary']['selected_features']),-i))
    if chosen!=result['selected_trial'] or rows[2]['selected_features']!=trials[chosen]['summary']['selected_features']:
        raise ValueError('Revised selection does not follow the validation-only rule.')
