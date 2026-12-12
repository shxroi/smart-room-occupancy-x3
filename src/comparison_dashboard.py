"""Read and present completed matched sensor experiments; never train in Streamlit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .config import DATA_PATH
from .comparison_results import validate_comparison


@st.cache_data(show_spinner=False)
def _read_comparison(path: str, modified_ns: int) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_completed_comparison(artifacts_dir: Path) -> dict | None:
    path=artifacts_dir/'sensor_comparison.json'
    if not path.exists():
        return None
    result=_read_comparison(str(path),path.stat().st_mtime_ns)
    validate_comparison(result)
    return result


def comparison_is_current(result: dict, artifacts_dir: Path) -> bool:
    """Keep an archived comparison visible but identify changes to its data/deployment."""
    protocol=result['protocol']
    deployed_hash=hashlib.sha256((artifacts_dir/'results.json').read_bytes()).hexdigest()
    data_hash=hashlib.sha256(DATA_PATH.read_bytes()).hexdigest() if DATA_PATH.exists() else None
    return (deployed_hash==protocol['deployed_results_sha256'] and data_hash==protocol['data_sha256'])


def show_sensor_comparison(artifacts_dir: Path) -> bool:
    st.subheader('Perbandingan Revisi Karakteristik Sensor — Sebelum vs Sesudah')
    try:
        result=read_completed_comparison(artifacts_dir)
    except (ValueError,KeyError,OSError) as error:
        st.warning(f'Hasil perbandingan belum dapat dibaca: {error}')
        return False
    if result is None:
        st.info('Hasil eksperimen terkontrol belum tersedia. Bagian ini akan menampilkan perbandingan fitness lama dan revisi karakteristik sensor setelah training selesai.')
        return False
    protocol=result['protocol']
    before,after=result['comparison'][1:3]
    chosen=result['objective_trials'][result['selected_trial']]
    hp=protocol['rnn_hp']
    if not comparison_is_current(result,artifacts_dir):
        st.warning('Dataset atau model utama sudah berubah sejak eksperimen ini dibuat. Hasil di bawah adalah arsip eksperimen; jangan menyamakan angkanya dengan model utama yang sekarang dimuat.')
    st.caption(
        f"Eksperimen terpisah • budget {protocol['budget']} • {len(protocol['seeds'])} seed • maksimal {protocol['final_epochs']} epoch per model • "
        f"{protocol['test_samples']:,} test window yang sama. Fitness lama diuji ulang dengan budget yang sama. "
        'Semua kondisi memakai baseline RNN tetap tanpa tuning PSO, agar perubahan pemilihan sensor dapat dibandingkan.'
    )
    a,b,c,d=st.columns(4)
    a.metric('Macro-F1 sebelum',f"{before['f1_macro']:.4f}",help='Rata-rata test Macro-F1 dari fitness lama yang diuji ulang; bukan angka Model D pada sidebar.')
    b.metric('Macro-F1 sesudah',f"{after['f1_macro']:.4f}",help='Rata-rata test Macro-F1 mask revisi yang dipilih menggunakan validation set.')
    c.metric('Δ Macro-F1',f"{100*after['delta_f1']:+.2f} pp",help='Sesudah dikurangi sebelum, dirata-ratakan pada pasangan seed yang sama. pp = percentage point, bukan persentase kenaikan relatif.')
    d.metric('Kanal sebelum → sesudah',f"{before['n_features']} → {after['n_features']}")
    if before['selected_features']==after['selected_features']:
        st.info('Fitness lama dan revisi memilih kanal yang sama. Dengan konfigurasi dan seed yang identik, hasil RNN juga sama; eksperimen ini tidak menunjukkan peningkatan dari revisi.')
    else:
        direction='lebih tinggi' if after['delta_f1']>0 else 'lebih rendah' if after['delta_f1']<0 else 'sama'
        st.info(
            f"Mean test Macro-F1 revisi {direction} dibanding fitness lama. "
            'Baca selisih bersama variasi tiap seed; hasil ini belum membuktikan perbedaan yang signifikan secara statistik.'
        )
    st.caption(
        '“Sebelum” memakai bonus skor arah pembacaan antar-kelas. “Sesudah” memakai relevansi mutual information: PIR diskret, kanal lain kontinu; '
        f"penalti redundansi mengikuti γ={chosen['params']['gamma']:g}. Kandidat revisi dipilih dari validation F1, bukan test score."
    )
    if chosen['params']['gamma']==0:
        st.caption('Konfigurasi revisi terpilih memiliki γ=0, sehingga penalti redundansinya tidak aktif. Kandidat dengan penalti redundansi tetap diuji dan dapat diperiksa pada tab Protokol & hasil per seed.')
    main,characteristics,modalities,details=st.tabs([
        'Hasil sebelum / sesudah','Karakteristik & kanal terpilih','Eksperimen per jenis sensor','Protokol & hasil per seed'])
    labels=['Semua kanal (kontrol)','Sebelum: fitness lama','Sesudah: karakteristik sensor']
    with main:
        rows=result['comparison']
        fig=go.Figure(go.Bar(x=labels,y=[r['f1_macro'] for r in rows],
            error_y=dict(type='data',array=[r['f1_macro_std'] for r in rows]),
            marker_color=['#94A3B8','#F59E0B','#2563EB'],
            text=[f"{r['f1_macro']:.4f}" for r in rows],textposition='outside'))
        fig.update_layout(yaxis=dict(title='Test Macro-F1 (mean ± std antar-seed)',range=[0,1.08]),
                          height=350,margin=dict(t=25,b=45))
        st.plotly_chart(fig,width='stretch')
        st.dataframe(pd.DataFrame([{
            'Kondisi':label,'Kanal':r['n_features'],
            'Macro-F1 (mean ± std)':f"{r['f1_macro']:.4f} ± {r['f1_macro_std']:.4f}",
            'Accuracy (mean ± std)':f"{100*r['accuracy']:.2f}% ± {100*r['accuracy_std']:.2f} pp",
            'MAE expected (orang)':f"{r['mae_exp']:.4f} ± {r['mae_exp_std']:.4f}",
        } for label,r in zip(labels,rows)]),hide_index=True,width='stretch')
        paired=pd.DataFrame([{
            'Seed':old['seed'],'F1 sebelum':old['metrics']['f1_macro'],
            'F1 sesudah':new['metrics']['f1_macro'],
            'Δ F1 (pp)':100*(new['metrics']['f1_macro']-old['metrics']['f1_macro']),
        } for old,new in zip(before['runs'],after['runs'])])
        st.caption('Perbandingan berpasangan: satu baris untuk seed yang sama. Error bars di atas adalah ±1 standard deviation, bukan confidence interval 95%.')
        st.dataframe(paired,hide_index=True,width='stretch')
        with st.expander('Cara membaca angka perbandingan'):
            st.markdown(
                '- **Macro-F1 (0–1):** keseimbangan ketepatan prediksi dan kemampuan menemukan tiap kelas 0, 1, 2, dan 3 orang; keempat kelas berbobot sama. Lebih tinggi lebih baik.\n'
                '- **Accuracy:** proporsi test window yang kelas prediksinya benar.\n'
                '- **MAE expected:** rata-rata jarak antara perkiraan jumlah orang berbasis probabilitas dan jumlah sebenarnya. Lebih kecil lebih baik; satuannya orang.\n'
                '- **Mean ± std:** rata-rata hasil beberapa seed dan seberapa bervariasi hasilnya. Seed mengatur keacakan inisialisasi training.\n'
                '- **Δ F1 (pp):** `(F1 sesudah − F1 sebelum) × 100`. Contoh 0,90 menjadi 0,92 berarti naik 2 percentage points.\n'
                '- **Kanal:** satu jenis pembacaan, misalnya suhu S1; bukan jumlah perangkat fisik. Semua angka hasil diperoleh dari evaluasi model, bukan dari slider dashboard.'
            )
    with characteristics:
        st.caption('Nilai relevansi dihitung hanya dari training data. Satuan dan estimator berbeda sesuai karakter kanal; Selected menunjukkan hasil GA, bukan keadaan sensor menyala/mati.')
        records=[{'Kanal':r['feature'],'Jenis':r['modality'],'Unit':r['unit'],
                  'Estimator MI':r['estimator'],'Relevansi MI / H(Y)':r['relevance'],
                  'Sebelum':r['feature'] in before['selected_features'],
                  'Sesudah':r['feature'] in after['selected_features']} for r in result['characteristics']['rows']]
        st.dataframe(pd.DataFrame(records),hide_index=True,width='stretch')
        st.markdown('**Fitness yang dibandingkan**')
        st.latex(r'F_{lama}=F_{val}-\lambda k/d+\beta\bar{s}')
        st.latex(r'F_{revisi}=F_{val}-\lambda k/d+\beta\overline{I(X_j;Y)/H(Y)}-\gamma\overline{|\rho_{ij}|}')
        st.caption('F_val = validation Macro-F1; k/d = proporsi kanal; s = skor arah lama; I/H = relevansi MI ternormalisasi; ρ = Spearman antarpasangan kanal. Koefisien adalah pilihan eksperimen.')
        st.dataframe(pd.DataFrame([{
            'Kondisi':label, 'λ':r['params']['lam'],'β':r['params']['beta'],'γ':r['params'].get('gamma',0),
            **r['fitness_components'],
        } for label,r in [('Sebelum',result['objective_trials'][0]),('Sesudah',chosen)]]),hide_index=True,width='stretch')
        st.caption('λ mengatur penalti jumlah kanal, β mengatur bonus relevansi, dan γ mengatur penalti kemiripan informasi antarkanal. Nilai 0 menonaktifkan komponen itu. Angka bobot merupakan konfigurasi eksperimen, bukan standar fisik sensor. Fitness = val_f1 − size_penalty + relevance_bonus − redundancy_penalty; fitness tidak sama dengan test Macro-F1 pada KPI. Nilai fitness dari dua rumus berbeda tidak dapat langsung dianggap sebagai peningkatan akurasi.')
    with modalities:
        st.caption('Only = hanya jenis sensor tersebut; Without = seluruh kanal kecuali jenis itu. Δ F1 membandingkan setiap seed dengan kontrol semua kanal. Ini mengukur kegunaan prediktif, bukan pengaruh sebab-akibat fisik.')
        experiments=result['sensor_experiments']
        fig=go.Figure(go.Bar(y=[r['experiment'] for r in experiments],x=[r['f1_macro'] for r in experiments],
            orientation='h',error_x=dict(type='data',array=[r['f1_macro_std'] for r in experiments]),
            marker_color=['#2563EB' if r['experiment'].startswith('Only ') else '#14B8A6' for r in experiments]))
        fig.add_vline(x=result['comparison'][0]['f1_macro'],line_dash='dash',line_color='#F59E0B',
                      annotation_text='Kontrol semua kanal')
        fig.update_layout(height=470,xaxis=dict(title='Test Macro-F1 (mean ± std)',range=[0,1.08]),
                          yaxis=dict(autorange='reversed'),margin=dict(t=30,b=40))
        st.plotly_chart(fig,width='stretch')
        st.dataframe(pd.DataFrame([{'Eksperimen':r['experiment'],'Kanal':r['n_features'],
            'Macro-F1':r['f1_macro'],'Std F1':r['f1_macro_std'],
            'Δ F1 vs semua kanal (pp)':100*r['delta_f1'],
            'Std selisih berpasangan (pp)':100*r['delta_f1_std']} for r in experiments]),hide_index=True,width='stretch')
    with details:
        st.write(f"Dibuat: {result['created_at']} · Seeds: {protocol['seeds']} · Blok waktu: {protocol['n_blocks']}")
        st.write(f"RNN tetap: units={hp['units']}, window={hp['seq_len']}, dropout={hp['dropout']}, lr={hp['lr']}, batch={hp['batch']}.")
        cfg=protocol['ga_config']
        st.write(f"Budget GA per objective: populasi {cfg['pop']}, maksimum {cfg['gens']} generasi, {cfg['runs']} run, {cfg['epochs']} epoch evaluasi kandidat. Early stopping dapat mengakhiri training lebih cepat.")
        st.caption('Baseline lama dan tiap kandidat revisi menggunakan inisialisasi GA yang sama. Revisi mencoba tiga konfigurasi bobot, sedangkan baseline satu konfigurasi: budget per objective sama, tetapi total pencarian revisi lebih besar. Kandidat revisi dipilih berdasarkan validation F1, lalu jumlah kanal lebih sedikit jika seri. Mask sebelum/sesudah dikunci sebelum evaluasi test; kondisi kontrol dan Only/Without ditentukan sejak awal.')
        st.dataframe(pd.DataFrame([{'Objective':r['variant'],'Validation F1':r['validation_f1'],
            'Kanal':len(r['summary']['selected_features']),'β':r['params']['beta'],
            'γ':r['params'].get('gamma',0),'Revisi terpilih':i==result['selected_trial']}
            for i,r in enumerate(result['objective_trials'])]),hide_index=True,width='stretch')
        st.dataframe(pd.DataFrame([{'Kondisi':r['experiment'],'Seed':run['seed'],'Epoch dijalankan':run['epochs_run'],
            'Validation F1':run['validation_f1'],'Test F1':run['metrics']['f1_macro'],
            'Test accuracy':run['metrics']['accuracy'],'MAE expected':run['metrics']['mae_exp']}
            for r in result['comparison']+result['sensor_experiments'] for run in r['runs']]),hide_index=True,width='stretch')
        st.caption('KPI dan simulasi utama tetap memakai model deployment yang tersimpan. Hasil eksperimen ini tidak otomatis menggantinya. Protokol blocked split juga bukan pengujian forecast murni ke masa depan.')
        st.download_button('Download hasil eksperimen revisi (JSON)',json.dumps(result,indent=2),
                           file_name='sensor_comparison.json',mime='application/json')
    st.divider()
    return True
