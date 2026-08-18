from pathlib import Path
import requests, zipfile, shutil

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/"data/raw"
RAW.mkdir(parents=True,exist_ok=True)

URLS=[
 "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
 "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1",
]

required=["train_FD001.txt","test_FD001.txt","RUL_FD001.txt"]

if all((RAW/f).exists() for f in required):
    print("FD001 data already present.")
    raise SystemExit

zip_path=RAW/"CMAPSSData.zip"
last=None
for url in URLS:
    try:
        print("Downloading:",url)
        with requests.get(url,stream=True,timeout=120) as r:
            r.raise_for_status()
            with open(zip_path,"wb") as f:
                for chunk in r.iter_content(1024*1024):
                    if chunk: f.write(chunk)
        break
    except Exception as e:
        last=e
else:
    raise RuntimeError(f"Download failed: {last}")

with zipfile.ZipFile(zip_path) as z:
    z.extractall(RAW)

for p in RAW.rglob("*.txt"):
    if p.name in required and p.parent != RAW:
        shutil.copy2(p,RAW/p.name)

missing=[f for f in required if not (RAW/f).exists()]
if missing: raise FileNotFoundError(missing)
print("FD001 data ready:", RAW)
