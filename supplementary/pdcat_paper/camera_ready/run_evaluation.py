"""Optional fresh inference run; requires explicit endpoint and new output path."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',choices=['primary','natural','sweep'],required=True)
    parser.add_argument('--load',choices=['low','high','midlow','medium'],required=True)
    parser.add_argument('--endpoints',required=True,help='Three URL|model entries separated by semicolons')
    parser.add_argument('--output',required=True,help='A new directory; never overwrite archived results')
    parser.add_argument('--execute',action='store_true',help='Actually make model calls; otherwise print the command')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]; poc=root/'pdcat_poc'; out=Path(args.output).resolve()
    if args.group!='sweep' and args.load not in ['low','high']: parser.error('Primary/natural have only low/high loads')
    if out.exists(): parser.error('Output directory must not already exist')
    rates={'low':.5237273469654771,'high':.8226942013191318,'midlow':.5984690605538907,'medium':.6732107741423043}
    task=poc/('results_e2r/shift_gsm8k_tasks.json' if args.group=='natural' else 'results_e2c/e2c_tasks.json')
    arms={'primary':'singleE,singleJ,r0xinf,r0x0,r6xinf,r12xinf,r24xinf,rinfxinf,oracle,mlp,cgat,hgnn,greedy',
          'natural':'naturalSingle,naturalTeam','sweep':'singleE,r6xinf,rinfxinf,oracle'}[args.group]
    command=[sys.executable,str(poc/'_e2c3_run.py'),'--tasks',str(task),'--split','test','--seeds','301,302,303,304,305',
             '--source-dir',str(poc/'results_e2c3'),'--results-dir',str(out),'--tier-of-instance','0,0,1,2',
             '--tier-endpoints',args.endpoints,'--arms',arms,'--pressure',args.load,'--device','cpu','--tag','fresh_'+args.group+'_'+args.load]
    print(' '.join(command))
    if not args.execute:return
    out.mkdir(parents=True)
    shutil.copy2(poc/'results_e2c3/prior.json',out/'prior.json')
    (out/'arrival_rates.json').write_text(json.dumps({args.load:{'rate':rates[args.load]}}),encoding='utf8')
    raise SystemExit(subprocess.call(command,cwd=poc))

if __name__=='__main__': main()
