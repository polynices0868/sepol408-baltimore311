"""Rebuild a minimal modelling input from supplied source ZIPs. Run from any directory."""
from pathlib import Path
import argparse, tempfile, zipfile, hashlib, json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent

def run(src):
    import geopandas as gpd
    files={k:src/v for k,v in {'clean':'baltimore_311(1).zip','duplicate':'baltimore_311(2).zip','tract':'baltimore_tract_summary_2025_integrated(1)(1).zip','boundary':'tl_2025_24_tract.zip','reference':'Baltimore_311_reference_experiments.zip'}.items()}
    sha=lambda b:hashlib.sha256(b).hexdigest()
    with zipfile.ZipFile(files['clean']) as a,zipfile.ZipFile(files['duplicate']) as b:
        hashes=lambda z:{n:sha(z.read(n)) for n in z.namelist() if not n.endswith('/') and not n.startswith('__MACOSX/')}
        assert hashes(a)==hashes(b), 'Duplicate source ZIPs differ'
        r=pd.read_csv(a.open(next(n for n in a.namelist() if n.endswith('baltimore311_2025_clean.csv'))),dtype={'sr_number':str})
    with zipfile.ZipFile(files['tract']) as z:
        t=pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('/baltimore_tract_summary_2025_integrated.csv') or n=='baltimore_tract_summary_2025_integrated.csv')),dtype={'GEOID':str})
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(files['boundary']) as z: z.extractall(tmp)
        g=gpd.read_file(next(Path(tmp).rglob('*.shp'))).query('COUNTYFP=="510"')
        p=gpd.GeoDataFrame(r,geometry=gpd.points_from_xy(r.longitude,r.latitude),crs=4326).to_crs(g.crs)
        j=gpd.sjoin(p,g[['GEOID','geometry']],how='left',predicate='within')
        d=j.dropna(subset=['GEOID']).drop(columns=['geometry','index_right']).merge(t.iloc[:,:9],on='GEOID',validate='many_to_one').reset_index(drop=True)
    assert len(r)==16401 and len(d)==16032 and d.sr_number.is_unique and d.GEOID.nunique()==199
    for typ,n in {'pothole':7531,'streetlight_bge':8191,'streetlight_city':310}.items():
        assert (d.request_group==typ).sum()==n
        assert np.array_equal(d[d.request_group==typ].groupby('GEOID').size().reindex(t.GEOID,fill_value=0),t[typ+'_count'])
    assert np.allclose(d.groupby('GEOID').wait_days.mean().reindex(t.GEOID),t.mean_wait_days,atol=1e-8)
    cols=['sr_number','GEOID','request_group','origin','created_month','created_day_of_week','created_hour','wait_days','pct_families_under50k','pct_black_nonhispanic','pct_hispanic']
    with zipfile.ZipFile(files['reference']) as z:
        old=pd.read_csv(z.open('requests_reconstructed.csv'),dtype={'GEOID':str,'sr_number':str})
        oldsplit=pd.read_csv(z.open('results/splits.csv'),dtype={'GEOID':str,'sr_number':str})
    pd.testing.assert_frame_equal(d[cols],old[cols],check_exact=False,rtol=1e-10,atol=1e-10)
    d[cols].to_csv(ROOT/'data/model_input.csv',index=False);oldsplit.to_csv(ROOT/'data/reference_splits.csv',index=False)
    audit={'clean_rows':len(r),'matched_rows':len(d),'tracts':d.GEOID.nunique(),'type_counts':d.request_group.value_counts().to_dict(),'duplicate_zip_contents_identical':True,'per_tract_type_counts_match':True,'per_tract_mean_wait_match':True,'previous_reconstruction_match':True,'source_sha256':{k:sha(v.read_bytes()) for k,v in files.items()},'model_input_sha256':sha((ROOT/'data/model_input.csv').read_bytes())}
    (ROOT/'results/data_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source-dir',type=Path,required=True);run(ap.parse_args().source_dir)
