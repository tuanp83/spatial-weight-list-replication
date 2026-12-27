"""Check data/provinces_panel.csv against the original publications, cell by cell.

Usage (from code/):  python verify_sources.py SOURCES_DIR
SOURCES_DIR must contain the files listed in README.md, section "Data":
  - Statistical Yearbook of Vietnam 2019, 2022 and 2024 (January 2026 edition), as PDF;
  - the ten VCCI files of PCI subindex scores, PCI 2015 to PCI 2024 (xlsx).
Files are found by the patterns in YEARBOOKS and PCI_GLOB below. Requires PyMuPDF (fitz) and openpyxl.
Prints, for every variable and year, the number of cells compared and the largest absolute difference.
"""
import glob, os, re, sys, unicodedata
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore', category=UserWarning)
import fitz

HERE = os.path.dirname(os.path.abspath(__file__))
D = pd.read_csv(os.path.join(HERE, '..', 'data', 'provinces_panel.csv'))
IDS = sorted(D.id.unique())

# (file pattern, variable, PDF pages (1-based), years whose printed values the panel uses)
YEARBOOKS = [
    ('*2019*.pdf', 'pop', [100, 101], range(2015, 2020)),                 # Average population by province
    ('*2019*.pdf', 'firms_new', [322, 323], range(2016, 2020)),           # Newly registered enterprises by province
    ('*2022*.pdf', 'grdp_pc', [260, 261], range(2018, 2020)),             # GRDP per capita by province
    ('NG-TONG-CUC-2024_OKIN_Final.pdf', 'pop', [106, 107], range(2020, 2025)),
    ('NG-TONG-CUC-2024_OKIN_Final.pdf', 'grdp_pc', [254, 255], range(2020, 2025)),
    ('NG-TONG-CUC-2024_OKIN_Final.pdf', 'firms_new', [392, 393], range(2020, 2025)),
]
PCI_GLOB = '*PCI*20[12][0-9]*.xlsx'

ALIAS = {'ho-chi-minh': 'ho-chi-minh-city', 'tp-ho-chi-minh': 'ho-chi-minh-city', 'tp-hcm': 'ho-chi-minh-city', 'hcm': 'ho-chi-minh-city',
         'hcmc': 'ho-chi-minh-city', 'tphcm': 'ho-chi-minh-city', 'hue': 'thua-thien-hue', 'tt-hue': 'thua-thien-hue',
         'brvt': 'ba-ria-vung-tau', 'dac-lac': 'dak-lak', 'dac-nong': 'dak-nong', 'bac-can': 'bac-kan'}


def norm(s):
    s = str(s).replace('Đ', 'D').replace('đ', 'd')
    s = ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn').lower()
    s = re.sub(r'^(tp\.?|thanh pho)\s*', '', s.strip())
    s = re.sub(r'[^a-z]+', '-', s).strip('-')
    return ALIAS.get(s, s)


NUM = re.compile(r'^-?[\d\.]+(,\d+)?$')
def tonum(s): return float(s.replace('.', '').replace(',', '.'))   # Vietnamese number format


def header_years(doc, page):
    t = doc[page - 1].get_text()
    return [int(y) for y in re.findall(r'\b(20[12]\d)\b', t.split('CẢ NƯỚC')[0])]


def read_table(doc, pages, ncol):
    out = {}
    for pg in pages:
        lines = [l.strip() for l in doc[pg - 1].get_text().split('\n') if l.strip()]
        i = 0
        while i < len(lines):
            p = norm(lines[i])
            if p in IDS:
                vals, j = [], i + 1
                while j < len(lines) and len(vals) < ncol and (NUM.match(lines[j].replace(' ', '')) or lines[j] in ('-', '..')):
                    v = lines[j].replace(' ', ''); vals.append(None if v in ('-', '..') else tonum(v)); j += 1
                if len(vals) == ncol: out[p] = vals
                i = j
            else:
                i += 1
    return out


def find(src, pattern):
    f = sorted(glob.glob(os.path.join(src, pattern)))
    if not f: sys.exit(f'missing file {pattern} in {src}')
    return f[0]


def yearbooks(src):
    rows = []
    for pattern, var, pages, keep in YEARBOOKS:
        f = find(src, pattern); doc = fitz.open(f); yrs = header_years(doc, pages[0])
        T = read_table(doc, pages, len(yrs))
        assert len(T) == 63, (f, var, len(T))
        for p, vals in T.items():
            for y, v in zip(yrs, vals):
                if y in keep:
                    c = D.loc[(D.id == p) & (D.year == y), var].iloc[0]
                    rows.append(dict(source=os.path.basename(f), var=var, year=y, id=p, printed=v, panel=c))
    return pd.DataFrame(rows)


def pci(src):
    rows = []
    for f in sorted(glob.glob(os.path.join(src, PCI_GLOB))):
        yr = int(re.search(r'PCI_?(20\d\d)', f).group(1))
        if yr in (2015, 2016):   # ranked layout: column 2k-1 province names, column 2k scores of subindex k
            raw = pd.read_excel(f, sheet_name=0, header=None).iloc[1:]
            pairs = [(k, raw.iloc[:, 2 * k - 1].map(norm), raw.iloc[:, 2 * k]) for k in range(1, 11)]
            items = [(k, p, b) for k, nm, sc in pairs for p, b in zip(nm, sc) if p in IDS]
        else:
            df = pd.read_excel(f, sheet_name=0, header=0)
            cols = {int(m.group(1)): c for c in df.columns if (m := re.match(r'\s*CSTP\s*(\d+)', str(c)))}
            assert sorted(cols) == list(range(1, 11)), f
            df['id'] = df.iloc[:, 0].map(norm)
            items = [(k, r.id, r[c]) for _, r in df[df.id.isin(IDS)].iterrows() for k, c in cols.items()]
        for k, p, b in items:
            c = D.loc[(D.id == p) & (D.year == yr), f'pci_{k}'].iloc[0]
            rows.append(dict(source=os.path.basename(f), var=f'pci_{k}', year=yr, id=p, printed=float(b), panel=float(c)))
    R = pd.DataFrame(rows)
    # some VCCI files list one province twice with identical scores; keep one copy
    assert R.groupby(['var', 'year', 'id']).printed.nunique().max() == 1
    return R.drop_duplicates(['var', 'year', 'id'])


if __name__ == '__main__':
    src = sys.argv[1]
    for name, R in (('Statistical Yearbooks', yearbooks(src)), ('VCCI PCI files', pci(src))):
        R['diff'] = (R.printed - R.panel).abs()
        g = R.groupby(['var', 'year'] if name.startswith('Stat') else ['year'])['diff'].agg(['count', 'max'])
        print(f'== {name}: {len(R)} cells, largest absolute difference {R["diff"].max():.2g}')
        print(g.to_string(), flush=True)
