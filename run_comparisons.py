"""统一复跑传统投影、时间平滑、前版规则、学习判决和新方法。

默认从区域RGB及冻结POS区域谱缓存开始，重算其他投影与GLS辅助谱，
重新训练按人隔离的五折模型。需要Python 3.11，不需要GPU或联网。
"""
from pathlib import Path
import argparse,datetime,json,os,shutil,subprocess,sys,time
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1')
ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,help='新的运行目录，必须不存在')
    ap.add_argument('--cached-features',action='store_true',help='跳过FFT谱/候选重建；五折模型及REHAC仍重新计算')
    a=ap.parse_args();started=time.perf_counter()
    target=(a.out or ROOT/'results'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S')).resolve()
    if target.exists():raise SystemExit('运行目录已存在。请换一个新--out目录，保留历史结果。')
    work=target/'work';work.mkdir(parents=True)
    for name in ['src','baselines','inputs','reference_results']:shutil.copytree(ROOT/name,work/name)
    for p in ROOT.glob('protocol_*.json'):shutil.copy2(p,work/p.name)
    for d in ['runs','outputs','temp']:(work/d).mkdir()
    logs=target/'logs';logs.mkdir();os.environ['TEMP']=os.environ['TMP']=str(work/'temp')
    def run(name):
        print('运行',name,flush=True)
        with (logs/(Path(name).stem+'.log')).open('w',encoding='utf-8') as file:
            subprocess.run([sys.executable,'-I','-X','utf8','-B',str(work/'src'/name)],cwd=work,stdout=file,stderr=subprocess.STDOUT,check=True)
    if not a.cached_features:
        import numpy as np
        run('color_bank.py');run('candidate_features.py')
        for name,filename,keys in [('bank_v1','spectra.npz',['power','rgb_coeff']),('candidates_v1','features.npz',['X'])]:
            actual=np.load(work/'runs'/name/filename);previous=np.load(work/'inputs/prior_runs'/name/filename)
            for key in keys:assert np.allclose(actual[key],previous[key],atol=1e-9,rtol=1e-9,equal_nan=True),(name,key)
            for p in (work/'runs'/name).iterdir():
                if p.is_file():shutil.copy2(p,work/'inputs/prior_runs'/name/p.name)
    for name in ['region_symmetry.py','rescue_gate.py','compare_worker.py']:run(name)
    for p in (work/'outputs').iterdir():shutil.copy2(p,target/p.name)
    receipt=json.loads((target/'verification.json').read_text(encoding='utf-8'))
    receipt.update(from_RGB_and_frozen_POS_cache=not a.cached_features,python=sys.version,
        total_elapsed_seconds=time.perf_counter()-started,raw_face_videos_reopened=False,
        note='Reproducibility replay of existing development data; no new independent validation.')
    (target/'run_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print('完成，所有对照已重新计算并通过核对。结果目录：',target,flush=True)

if __name__=='__main__':main()
