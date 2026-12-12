"""Train matched sensor comparisons without replacing the deployed model."""
import argparse
import os
from pathlib import Path

# Small RNN batches avoid CPU thread oversubscription; every condition uses these settings.
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')

def main():
    from src.config import ROOT_DIR
    from src.sensor_comparison import run_sensor_comparison
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fast',action='store_true',help='Use reduced budget; default is full, five seeds and up to 45 epochs.')
    parser.add_argument('--output',type=Path,default=ROOT_DIR/'artifacts/sensor_comparison.json')
    parser.add_argument('--cache-dir',type=Path,default=ROOT_DIR/'tmp/sensor_comparison_cache')
    args=parser.parse_args()
    run_sensor_comparison(args.output,args.cache_dir,fast=args.fast)

if __name__=='__main__':
    main()
