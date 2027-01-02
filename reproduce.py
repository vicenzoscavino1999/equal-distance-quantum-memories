"""Reproduce the numerical results, tables and figures from the included data."""
from fractions import Fraction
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
os.environ.update(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1")
if not __debug__:
    raise SystemExit("Run Python without -O or -OO and unset PYTHONOPTIMIZE.")
sys.path.insert(0, str(A))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def manifest():
    """Validate all distributed files while allowing a local virtual environment."""
    lines = (ROOT / "SHA256SUMS").read_text("utf8").splitlines()
    names = set()
    for line in lines:
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or digest(path) != expected:
            raise SystemExit(f"Missing or changed file: {name}. Extract a fresh copy of the archive.")
        names.add(name)
    assert len(names) == len(lines)
    # Check the source and data directories, leaving unrelated tools outside them alone.
    paths = list(ROOT.iterdir())
    for folder in ("analysis", "figures", "tables"):
        paths.extend((ROOT / folder).rglob("*"))
    extra = {file.relative_to(ROOT).as_posix() for file in paths
             if file.is_file() and file.suffix in {".py", ".cpp", ".tex", ".bib", ".bin",
                                                   ".npz", ".json", ".pdf", ".gz", ".zip"}
             and file.name not in {"PRL_review.zip", "cover_letter.tex", "cover_letter.pdf"}} - names
    if extra:
        raise SystemExit("Unexpected files in the package: " + ", ".join(sorted(extra)))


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
        return {k.strip() for s in re.findall(r'\\(?:no)?cite[tp]?(?:\[[^\]]*\]){0,2}\{([^}]+)\}',tex) for k in s.split(',')}
    letter=(ROOT/'prl_main.tex').read_text('utf8')
    supp=(ROOT/'prl_supplement.tex').read_text('utf8')
    assert len(set(keys))==len(keys)
    assert set(keys)==cited(letter)|cited(supp),set(keys)^ (cited(letter)|cited(supp))
    only=cited(supp)-cited(re.sub(r'\\nocite\{[^}]+\}', '',letter))
    assert only==cited(bib),only^cited(bib)


def tables():
    import printed
    printed.check()


def scaling():
    run(A,"scaling.py")


def six(full):
    folder=A/'six'
    run(folder,'panel.py',*(['--replay'] if full else []))
    run(folder,'switch.py',*(['--replay'] if full else []))
    strip = json.loads((folder / "panel.json").read_bytes())["bounds"][-1]
    switch = json.loads((folder / "switch.json").read_bytes())["bounds"][-1]
    assert strip["d"] == switch["d"] == 121
    keep = Fraction(strip["D_max"], 10**6) / (1 - 2 * Fraction(switch["M_max"], 10**6))**2
    print(f"  d=121  P needs at least {1 // keep} attempts per retained trial "
          "to match M at full retention (99.8% joint confidence).", flush=True)


def curve(full):
    folder = A / "six"
    run(folder, "noise_curve.py", *(["--resample"] if full else []))
    row = json.loads((folder / "tolerance.json").read_bytes())["results"][-1]
    gain = Fraction(row["gain_opt_min"])
    assert row["d"] == 241 and gain > Fraction(17, 10)
    print(f"  d=241  Noise tolerance ratio M/P at 10% logical error\n"
          f"  Matching estimate {row['gain'][0]:.2f}, optimal ratio > 1.70 "
          "(99.9% joint confidence).", flush=True)


def layouts(full):
    import link
    sizes=link.verified(resample=full)
    si=(ROOT/'prl_supplement.tex').read_text('utf8')
    main=(ROOT/'prl_main.tex').read_text('utf8')
    assert r'\mcrows{link}' in si and r'\label{tab:patches}' in si
    assert sizes['rounds']==25 and sizes['rank']==600
    small=sizes['rates'][-2]
    assert (small['d'],small['h'],small['g'],small['noise'],small['fail'],small['n'])==(7,6,4,.002,562,500000)
    v,table=link.typeset(sizes)
    for label in ('LowA','LowB','HighA','HighB'):
        assert v['link'+label]+r'\%' in main
    used=set(re.findall(r'\\result\{(\w+)\}',si))
    assert used=={'mcRowRank','linkSmall','linkFull','linkLow','linkLowA','linkLowB','linkMid','linkHigh','linkHighA','linkTotal'}
    for label in ("Low", "High"):
        print(f"  p={v['link'+label]}%  Matching error at 24 bits per round"
              f"  d=7  {v['link'+label+'A']}%    d=13  {v['link'+label+'B']}%", flush=True)
    macros = (ROOT / "tables/values.tex").read_text("utf8")
    expected = dict(re.findall(r'\\csname val@(\w+)\\endcsname\{(.*)\}', macros))
    assert {k: str(v[k]) for k in used} == expected
    for filename, rows in table.items():
        assert rows == (ROOT / "tables" / filename).read_text("utf8"), filename


def figures():
    with TemporaryDirectory() as t:
        stage=Path(t)
        (stage/'figures').mkdir()
        (stage/'analysis').mkdir()
        for n in ['figures.py','crossings.py']:
            shutil.copyfile(A/n,stage/'analysis'/n)
        for f in ['six/panel.json','six/switch.json','six/tolerance.json']:
            target=stage/'analysis'/f
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(A/f, target)
        run(stage/'analysis','figures.py')
        run(stage/'analysis','crossings.py')
        for name in ['figure1.pdf','figure2.pdf','figure3.pdf','crossings.pdf']:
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


def tolerance():
    run(A, 'last_reading.py')
    run(A, 'linear.py')


def fixedgroups():
    run(A, 'regions.py')


def main():
    steps = {
        "rigidity":   ("S1  Constraints on the final message", lambda: run(A, "rigidity.py")),
        "temporal":   ("S1 and S4  Switching at the last reading", lambda: run(A, "temporal.py")),
        "tolerance":  ("S2  Row votes and noise tolerance", tolerance),
        "stability":  ("S3  Extra bits in the final message", lambda: run(A, "stability.py")),
        "scaling":    ("S4  Paths and erasure bounds", scaling),
        "fixedgroups":("S4  Histories with the same earlier messages", fixedgroups),
        "curve":      ("Figure 2 and Table S2  Noise at fixed error", lambda: curve(args.resample)),
        "six":        ("Figure 3 and Table S3  Error and retention at fixed noise", lambda: six(args.resample)),
        "layouts":    ("Table S4  Patch choice at fixed width", lambda: layouts(args.resample)),
        "tables":     ("Numerical values in the text and tables", tables),
        "figures":    ("Four vector figures", figures),
        "references": ("Citations in both documents", references),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=steps, metavar="NAME",
                        help="Select one or more calculations: " + ", ".join(steps) + ".")
    parser.add_argument("--resample", action="store_true",
                        help="Repeat the seeded trials in the selected curve, six and layouts calculations.")
    parser.add_argument("--latex", action="store_true",
                        help="Also build the Letter and supplement twice and compare with the archived PDFs.")
    args = parser.parse_args()
    use = list(dict.fromkeys(args.only or steps))
    if args.resample and not set(use).intersection({"curve", "six", "layouts"}):
        parser.error("--resample needs at least one of curve, six or layouts.")
    if args.latex:
        if not all(shutil.which(exe) for exe in ("pdflatex", "bibtex")):
            parser.error("--latex requires pdfLaTeX and BibTeX on PATH. Omit it for the numerical results.")
        steps["pdf"] = ("Letter and Supplemental Material", pdf)
        use.append("pdf")

    started = time.monotonic()
    manifest()
    print("Repeating seeded simulations." if args.resample else "Using archived counts.", flush=True)
    # Independent computations can run concurrently. Each simulation manages its own workers.
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {}
        if not args.only and not args.resample:
            for label in ("temporal", "tolerance", "scaling", "fixedgroups"):
                jobs[label] = pool.submit(steps[label][1])
        for i, name in enumerate(use, start=1):
            title, compute = steps[name]
            print(f"[{i}/{len(use)}] {title}", flush=True)
            if name in jobs:
                jobs[name].result()
            else:
                compute()
    manifest()
    print(f"Reproduction complete. {len(use)} calculations in {time.monotonic()-started:.1f} s.")


if __name__ == "__main__":
    main()
