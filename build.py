"""Build the Letter, Supplemental Material and cover letter in fresh directories."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parent
DOCS=('prl_main','prl_supplement') + (('cover_letter',) if (ROOT/'cover_letter.tex').exists() else ())
WARN=re.compile(r'^!|undefined references|^Overfull|^LaTeX Warning|^(Package|Class|pdfTeX) .*Warning|Warning--|Missing character|multiply defined|^\(There (?:was|were).*error message',re.M|re.I)

def compile_pdf(name,p):
    p.mkdir()
    for f in [name+'.tex','settings.tex','prl_refs.bib']:
        shutil.copyfile(ROOT/f,p/f)
    for fold in ['figures','tables']:
        shutil.copytree(ROOT/fold,p/fold)
    env={**os.environ,'SOURCE_DATE_EPOCH':'1798243200','TZ':'UTC','FORCE_SOURCE_DATE':'1'}
    def run(*cmd):
        out=subprocess.run(cmd,cwd=p,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if out.returncode:
            raise RuntimeError(out.stdout.decode('utf-8','replace')[-2300:])
    def tex():
        run('pdflatex','-interaction=nonstopmode','-halt-on-error','-file-line-error',name+'.tex')
    tex()
    if name!='cover_letter':
        run('bibtex',name)
        tex()
    tex()
    def read(ext):
        if ext=='blg' and name=='cover_letter':return ''
        return (p/(name+'.'+ext)).read_text('utf8',errors='replace')
    if 'Rerun' in read('log'):tex()
    issues=[s for s in (read('log')+'\n'+read('blg')).splitlines() if WARN.search(s)]
    if issues:
        raise ValueError(name+'\n'+'\n'.join(issues))
    source=read('tex')
    defined=set(re.findall(r'\\csname val@(\w+)',(p/'tables/values.tex').read_text('utf8')))
    assert set(re.findall(r'\\result\{(\w+)\}',source))<=defined
    pdf=p/(name+'.pdf')
    print(name,hashlib.sha256(pdf.read_bytes()).hexdigest(),flush=True)
    return pdf

def main():
    with TemporaryDirectory() as tmp:
        t=Path(tmp)
        docs={}
        for name in DOCS:
            a=compile_pdf(name,t/(name+'-a'))
            b=compile_pdf(name,t/(name+'-b'))
            if a.read_bytes()!=b.read_bytes():raise ValueError('Two clean builds differ for '+name)
            docs[name]=a
        for name,f in docs.items():
            target=ROOT/f.name
            if not target.exists() or target.read_bytes()!=f.read_bytes():
                shutil.copyfile(f,target)
    print('All requested PDFs reproduced byte for byte.')

if __name__=='__main__':
    main()
