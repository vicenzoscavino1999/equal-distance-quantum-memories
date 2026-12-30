"""Numerical and typesetting checks for the PRL Letter. See README.md."""
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
A = ROOT / "analysis"
F = A / "finite"
R = A / "rounds"
os.environ.update(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1")
if not __debug__:
    raise SystemExit("Assertions must be enabled. Remove -O.")
sys.path.insert(0, str(A))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def manifest():
    pairs = [line.split("  ", 1) for line in (ROOT/"SHA256SUMS").read_text("utf8").splitlines()]
    names = {file for _, file in pairs}
    assert len(pairs) == len(names)
    for h, name in pairs:
        assert digest(ROOT/name) == h, name
    required = {t.relative_to(ROOT).as_posix() for t in ROOT.rglob("*")
                if t.is_file() and t.suffix in {".py",".cpp",".tex",".bib",".bin",".npz",".json",".pdf",".gz",".zip"} and t.name!="PRL_review.zip" and not t.name.startswith("cover_letter.")}
    assert required <= names, required-names
    print("Verified",len(pairs),"files.",flush=True)


def read(file):
    return json.loads(file.read_bytes())


def run(folder,*args):
    call = [sys.executable, "-X", "utf8", "-B", *map(str,args)]
    proc = subprocess.run(call, cwd=folder, capture_output=True)
    if proc.returncode:
        print((proc.stdout+proc.stderr).decode("utf8","replace")[-3400:],flush=True)
        raise RuntimeError(f"Failed in {folder.name} with {args}")


def references():
    bib=(ROOT/'prl_refs.bib').read_text('utf8')
    keys=re.findall(r'(?m)^@\w+\{([^,]+),',bib)
    def cited(tex):
        return {k.strip() for s in re.findall(r'\\(?:no)?cite[tp]?\{([^}]+)\}',tex) for k in s.split(',')}
    letter=(ROOT/'prl_main.tex').read_text('utf8')
    supp=(ROOT/'prl_supplement.tex').read_text('utf8')
    assert len(set(keys))==len(keys)
    assert set(keys)==cited(letter)|cited(supp),set(keys)^ (cited(letter)|cited(supp))
    only=cited(supp)-cited(re.sub(r'\\nocite\{[^}]+\}', '',letter))
    assert only==cited(bib),only^cited(bib)
    print(len(keys)-1,"bibliographic entries and the Supplemental Material note.",flush=True)


def tables():
    import printed
    printed.check()


def entropy():
    run(A/'entropy','calculate.py','--full')


def rounds(full):
    assert read(R/'base/design.json')==read(R/'estimates/design.json')['published']
    with TemporaryDirectory() as t:
        folder=Path(t)/'base'
        shutil.copytree(R/'base',folder)
        run(folder,'reproduce.py',*(['--resample'] if full else []))
    run(R,'verify.py',*(['--full'] if full else []))


def width48(full):
    """Two fixed 48-bit layouts. Keep sampled histories and compiler output private to this run."""
    from fractions import Fraction
    from math import floor, ceil
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)/'test'
        shutil.copytree(A/'width48',folder)
        shutil.copytree(R,Path(tmp)/'rounds')
        for line in (folder/'SHA256SUMS').read_text('utf8').splitlines():
            h,name=line.split('  ',1)
            assert digest(folder/name)==h,name
        ref=folder/'reference'
        if full:
            run(folder,'replay.py','--full')
        else:
            for f in ('result.json','bridge_A_131072_65536_4825614093766.npz','testB.npy'):
                shutil.copyfile(ref/f,folder/f)
            run(folder,'crosscheck.py')
        checks=read(folder/'checks.json')
        assert checks==read(ref/'checks.json')
        r,d=read(folder/'result.json'),read(folder/'design.json')
        assert r['design_sha']==digest(folder/'design.json')
        a,b=r['A'],r['B']
        assert a['N']==b['N']==d['nA']==d['nB']
        assert a['T']==d['length'] and a['cap']==d['maxlen']
        assert (a['seed'],b['seed'])==(d['seedA'],d['seedB'])
        assert d['inverse_tail']==1000
        direct=checks['direct']
        lo=100*Fraction(direct['lower'])*100000
        hi=100*Fraction(direct['upper'])*100000
        lo,hi=floor(lo),ceil(hi)
        assert lo>hi
        def pct(u):
            return f'{u//100000}.{u%100000:05d}'
        values=dict(mkLo=pct(lo),mkHi=pct(hi),mkGap=pct(lo-hi),
                    mkConf=f"{100-200/d['inverse_tail']:.1f}")
        numbers=dict(mkN=a['N'],mkLength=a['T'],mkCap=a['cap'],mkMiss=a['matching_failures'],
                     mkMarked=direct['A_successes'],mkStrip=direct['B_errors'],
                     mkEA=checks['A']['n'],mkEB=checks['B']['n'])
        values.update({k:f'{i:,}' for k,i in numbers.items()})
        print('48 bits per round:',values,flush=True)
        return values,{}


def temporal(full):
    run(A,'temporal.py',*(['--resample'] if full else []))


def scaling():
    run(A,"scaling.py")


def six(full,rebuild_paths):
    folder=A/'six'
    run(folder,'proof.py',*(['--rebuild-paths'] if rebuild_paths else []))
    for name in ('cold.py','checks.py'):
        run(folder,name)
    run(folder,'panel.py',*(['--replay'] if full else []))
    run(folder,'switch.py',*(['--replay'] if full else []))
    print("Verified the finite bounds for 24 groups and the three readouts on ten sizes.",flush=True)


def retention(full):
    """Reconstruct both sides of Corollary S1 from the circuit and the trial counts."""
    folder=A/'strip24'
    run(folder,'sampling.py',*(['--replay'] if full else []))
    numeric,rows=json.loads(subprocess.check_output([sys.executable,'-B','bounds.py','--typeset'],cwd=folder))
    letter,si=[(ROOT/name).read_text("utf8") for name in ("prl_main.tex","prl_supplement.tex")]
    used=lambda text:set(re.findall(r'\\result\{(st\w+)\}',text))
    assert used(si)==set(numeric) and used(letter)=={'stStart'}
    assert r'\datarows{strip}' in si
    assert r'Corollary~S1' in letter
    assert re.findall(r'\\begin\{corollary\}.*?\\label\{([^}]+)\}',si)==['cor:retention','cor:noise']
    print('Verified 24-group strip bounds and the seven-size comparison.',flush=True)
    return numeric,rows


def crossover(full):
    from crossover.limits import typeset
    limits, rows = typeset()
    main, si = [(ROOT/n).read_text('utf8') for n in ('prl_main.tex','prl_supplement.tex')]
    for text in (main,si):
        assert all(r'\result{'+k+'}' in text for k in ('cxLow','cxHigh'))
    assert r'\datarows{crossover}' in si
    assert set(limits) == set(re.findall(r'\\result\{(cx\w+)\}',si))
    if full:
        # Windows unloads the two native libraries when the child process exits.
        with TemporaryDirectory() as tmp:
            run(A/'crossover','validate.py',tmp)
        print('Verified all eight regenerated sample hashes and both posterior sweeps.')
    return limits, rows


def robustness():
    import robustness as rb
    values, rows = rb.check()
    sources = "\n".join((ROOT/n).read_text("utf8") for n in ("prl_main.tex", "prl_supplement.tex"))
    used = set(re.findall(r"\\result\{(rb\w+)\}", sources))
    assert used == set(values)
    return values, rows


def hardware():
    run(F,'kunlun_model.py','--check','kunlun_model.json')
    run(F,'record_risk.py','--check','record_risk.json')
    run(F,'distribution.py')
    from finite import kunlun_retention
    vals, rows = kunlun_retention.typeset()
    vals.update(family_values())
    return vals, rows


def family_values():
    data = read(F/'record_risk.json')
    vals = {}
    for b in 'XZ':
        census = data[b]['census']
        family = census['family']
        vals['fam'+b] = str(family['better_at_full'])
        vals['famQuota'+b] = str(len(census['better_refinements']))
    x = data['X']['census']['family']
    for key, n in [('Worst', x['worst_extension']),
                   ('Gap', x['best_distance_three']-x['worst_extension']),
                   ('Window', x['min_gap_after_deletion'])]:
        vals['fam'+key] = format(n, ',').replace(',', '{,}')
    return vals


def inclusion(full):
    cmd = [sys.executable, '-B', 'inclusion.py']
    if full:
        cmd.append('--resample')
    subprocess.run(cmd, cwd=A, check=True)


def layouts(full):
    import link,surface_mc
    sizes=link.verified(resample=full)['circuit']
    surface_mc.verified(resample=full)
    si=(ROOT/'prl_supplement.tex').read_text('utf8')
    main=(ROOT/'prl_main.tex').read_text('utf8')
    assert r'\mcrows{link}' in si and r'\label{tab:patches}' in si
    assert sizes['rounds']==25 and sizes['rank']==600
    small=sizes['rates'][-2]
    assert (small['d'],small['h'],small['g'],small['noise'],small['fail'],small['n'])==(7,6,4,.002,562,500000)
    v,table=link.typeset()
    assert v['linkHighA']+r'\%' in main
    used=set(re.findall(r'\\result\{(link\w+)\}',si))
    assert used=={'linkSmall','linkFull','linkLow','linkLowA','linkLowB','linkMid','linkHigh','linkHighA','linkTotal'}
    w,rows=surface_mc.typeset()
    print('Matched all six rows for d=7 and 13 at 24 bits per round.',flush=True)
    return {**{k:v[k] for k in used},**w},{**table,'si_circuit_mc.tex':rows['si_circuit_mc.tex']}


def figures():
    with TemporaryDirectory() as t:
        stage=Path(t)
        (stage/'figures').mkdir()
        (stage/'analysis').mkdir()
        for n in ['figures.py','crossings.py']:
            shutil.copyfile(A/n,stage/'analysis'/n)
        for f in ['finite/counts.json','crossover/results.json','six/panel.json','six/switch.json',
                  'rounds/estimates/stats_independent.json']:
            target=stage/'analysis'/f
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(A/f, target)
        run(stage/'analysis','figures.py')
        run(stage/'analysis','crossings.py')
        for name in ['figure1.pdf','figure2.pdf','figure3.pdf','crossings.pdf','retention.pdf']:
            assert digest(stage/'figures'/name)==digest(ROOT/'figures'/name),name


def pdf():
    with TemporaryDirectory() as t:
        temp=Path(t)
        for f in ['build.py','prl_refs.bib','prl_main.tex','prl_supplement.tex','settings.tex']:
            shutil.copyfile(ROOT/f,temp/f)
        for folder in ['figures','tables']:
            shutil.copytree(ROOT/folder,temp/folder)
        run(temp,'build.py')
        for f in ['prl_main.pdf','prl_supplement.pdf']:
            assert digest(temp/f)==digest(ROOT/f),f


def messages(full):
    folder=A/'parities'
    run(folder,'check.py',*(['--resample'] if full else []))
    numbers,rows=json.loads(subprocess.check_output([sys.executable,'-B','values.py'],cwd=folder))
    for name in ('prl_main.tex','prl_supplement.tex'):
        text=(ROOT/name).read_text('utf8')
        assert set(re.findall(r'\\result\{(bb\w+)\}',text))==set(numbers)
    return numbers,rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resample',action='store_true', help='Repeat all seeded simulations in addition to the offline analysis.')
    parser.add_argument('--latex',action='store_true',help='Also rebuild both PDFs twice using REVTeX, pdfLaTeX and BibTeX.')
    parser.add_argument("--rebuild-paths",action="store_true",help="Rebuild the path graph and check all transitions using C++17 in the six module.")
    steps={'references':references, 'tables':tables, 'entropy':entropy, 'rigidity':lambda: run(A,'rigidity.py'), 'scaling':scaling, 'six':lambda: six(args.resample,args.rebuild_paths), 'retention':lambda: retention(args.resample), 'rounds':lambda: rounds(args.resample),
           'crossover':lambda: crossover(args.resample),'robustness':robustness,'layouts':lambda: layouts(args.resample),
           'width48':lambda: width48(args.resample), 'temporal':lambda: temporal(args.resample), 'inclusion':lambda: inclusion(args.resample),
           'hardware':hardware,'figures':figures,
           'messages':lambda:messages(args.resample)}
    parser.add_argument('--only',choices=steps.keys(),nargs='+', help='Run just these modules.')
    parser.add_argument("--raw",type=Path,help="Compare packed records with five Kunlun inputs in a directory containing 18_6_3.")
    args=parser.parse_args()
    manifest()
    if args.resample and (not args.only or "rounds" in args.only or "crossover" in args.only):
        if os.name!="nt" or not shutil.which("cl"):
            parser.error("Use an x64 Native Tools Command Prompt with MSVC for compiled simulations.")
    use=args.only or list(steps)
    if args.raw:
        steps['raw']=lambda:run(F,'prepare.py',args.raw.resolve())
        use.append('raw')
    if args.latex:
        steps['pdf']=pdf
        use.append('pdf')
    generated=set()
    vals=dict(re.findall(r'\\csname val@(\w+)\\endcsname\{(.*)\}', (ROOT/'tables/values.tex').read_text('utf8')))
    # These independent checks spend most of their time in child processes.
    # Leave the larger resampling jobs sequential to bound peak memory.
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={}
        if not (args.only or args.resample):
            print("Starting the hardware and bicycle calculations in parallel.",flush=True)
            for label in ('hardware','messages'):
                jobs[label]=(time.monotonic(),pool.submit(steps[label]))
        for name in use:
            start=time.monotonic()
            print("Running",name,flush=True)
            if name in jobs:
                start,job=jobs[name]
                result=job.result()
            else:
                result=steps[name]()
            if result:
                v,rows=result
                for k in set(v)&vals.keys():
                    assert str(v[k])==vals[k],(k,v[k],vals[k])
                    generated.add(k)
                for n,text in rows.items():
                    assert text==(ROOT/'tables'/n).read_text('utf8'),n
            elapsed = '' if name in jobs else f" ({time.monotonic()-start:.1f} s)"
            print(f"OK {name}"+elapsed,flush=True)
    if not args.only:
        assert generated==set(vals),set(vals)-generated
    manifest()
    print("All requested checks passed.",flush=True)


if __name__=="__main__":
    main()
