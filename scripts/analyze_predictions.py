"""ForestWatch-AI: full-image comparison against heuristic candidates."""
import csv
import json
import numpy as np
import rasterio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from common import PROC_DIR, OUT_DIR, grid_of, compare_grids, read_band, finite_valid, save_geotiff, fatal

FILES = dict(ai='ai_loss_prediction', probability='ai_loss_probability', valid='ai_inference_valid_mask', comparable='ndvi_comparable_mask', labels='candidate_labels', ndvi_raw='hotspot_candidates_unfiltered', ndvi_filtered='hotspot_candidates_filtered', ndvi_2019='ndvi_2019', ndvi_2026='ndvi_2026', change='ndvi_change')

def count(m): return int(np.count_nonzero(m))
def ratio(a,b): return float(a/b) if b else 0.0

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {k: PROC_DIR / (v+'.tif') for k,v in FILES.items()}
    ref = grid_of(paths['ai'])
    a, masks = {}, {}
    for k,p in paths.items():
        if not p.exists(): fatal(f'Missing {p}')
        problems = compare_grids(ref, grid_of(p))
        if problems: fatal(f'{k}: {problems}')
        x,m,i = read_band(p)
        a[k], masks[k] = x, finite_valid(x,m,i['nodata'])
        print('Grid verified:',p.name)
    v = a['valid']==1
    if not v.any() or not np.isin(a['valid'],[0,1]).all() or not masks['valid'].all(): fatal('Invalid validity mask')
    if np.any(v & ~((a['comparable']==1)&masks['comparable'])): fatal('Comparable mask mismatch')
    for k in ('ai','probability','ndvi_raw','ndvi_filtered','ndvi_2019','ndvi_2026','change'):
        if np.any(v & ~masks[k]): fatal(f'Invalid values: {k}')
    for k in ('ai','ndvi_raw','ndvi_filtered'):
        if not np.isin(a[k][v],[0,1]).all(): fatal(f'Invalid classes: {k}')
    labels=a['labels']; prob=a['probability']; ai=a['ai']==1; raw=a['ndvi_raw']==1; filtered=a['ndvi_filtered']==1
    if not np.isin(labels,[0,1,255]).all(): fatal('Invalid labels')
    if np.any(v & np.isin(labels,[0,1]) & ~masks['labels']): fatal('Invalid known labels')
    if np.any(v & filtered & ~raw) or not np.array_equal(labels[v]==1,filtered[v]): fatal('Candidate label mismatch')
    if np.any((prob[v]<0)|(prob[v]>1)): fatal('Invalid score range')
    if not np.allclose(a['change'][v],(a['ndvi_2026']-a['ndvi_2019'])[v],atol=1e-5,rtol=0): fatal('NDVI change mismatch')
    with open(OUT_DIR/'ai_inference_summary.json',encoding='utf-8') as f: inference=json.load(f)
    threshold=float(inference['threshold'])
    if not np.isclose(threshold,.2,atol=1e-7,rtol=0) or not np.array_equal(ai[v],prob[v]>=threshold): fatal('Threshold mismatch')
    n=count(v)
    if n!=inference['valid_pixels'] or count(v&ai)!=inference['predicted_loss_pixels']: fatal('Inference summary mismatch')
    crs=ref['crs']; t=ref['transform']
    if crs is None or not crs.is_projected or not np.isclose(crs.linear_units_factor[1],1): fatal('Metre-based projected CRS required')
    area=abs(t.a*t.e-t.b*t.d)
    if not np.isfinite(area) or area<=0: fatal('Invalid pixel area')
    known=v & np.isin(labels,[0,1]); unknown=v & (labels==255)
    regions=dict(ai_loss=v&ai,ndvi_unfiltered=v&raw,ndvi_filtered=v&filtered,overlap_unfiltered=v&ai&raw,ai_only_unfiltered=v&ai&~raw,ndvi_only_unfiltered=v&~ai&raw,neither_unfiltered=v&~ai&~raw,overlap_filtered=v&ai&filtered,ai_only_filtered=v&ai&~filtered,ndvi_only_filtered=v&~ai&filtered,known_reference=known,unknown_reference=unknown,unknown_ai_loss=unknown&ai,unknown_ai_non_loss=unknown&~ai,known_ai_loss=known&ai)
    stats={k:dict(pixels=count(m),area_ha=count(m)*area/10000,area_km2=count(m)*area/1e6,percentage_of_valid_area=100*ratio(count(m),n)) for k,m in regions.items()}
    if sum(stats[k]['pixels'] for k in ('overlap_unfiltered','ai_only_unfiltered','ndvi_only_unfiltered','neither_unfiltered'))!=n or count(known)+count(unknown)!=n: fatal('Pixel accounting mismatch')
    tp=count(known&ai&(labels==1)); tn=count(known&~ai&(labels==0)); fp=count(known&ai&(labels==0)); fn=count(known&~ai&(labels==1))
    metrics=dict(true_positive=tp,true_negative=tn,false_positive=fp,false_negative=fn,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),iou=ratio(tp,tp+fp+fn),accuracy=ratio(tp+tn,tp+tn+fp+fn),evaluated_pixels=count(known))
    spatial=dict(ai_vs_unfiltered_ndvi_iou=ratio(count(v&ai&raw),count(v&(ai|raw))),ai_vs_filtered_ndvi_iou=ratio(count(v&ai&filtered),count(v&(ai|filtered))),ai_to_unfiltered_area_ratio=ratio(count(v&ai),count(v&raw)),unknown_fraction_of_ai_loss=ratio(count(unknown&ai),count(v&ai)),ai_loss_fraction_within_unknown=ratio(count(unknown&ai),count(unknown)))
    def describe(x):
        return dict(count=int(x.size),mean=float(x.mean()) if x.size else None,median=float(np.median(x)) if x.size else None,minimum=float(x.min()) if x.size else None,maximum=float(x.max()) if x.size else None,p05=float(np.percentile(x,5)) if x.size else None,p95=float(np.percentile(x,95)) if x.size else None)
    ndvi={}
    for k in ('ai_loss','ai_only_unfiltered','overlap_unfiltered','ndvi_only_unfiltered','unknown_ai_loss'):
        m=regions[k]; ndvi[k]={key:describe(a[src][m]) for key,src in [('ndvi_2019','ndvi_2019'),('ndvi_2026','ndvi_2026'),('ndvi_change','change'),('ai_score','probability')]}
        ndvi[k].update(fraction_ndvi_decreased=ratio(count(m&(a['change']<0)),count(m)),fraction_ndvi_increased=ratio(count(m&(a['change']>0)),count(m)))
    summary=dict(valid_pixels=n,pixel_area_m2=area,threshold=threshold,region_statistics=stats,full_image_weak_label_agreement=metrics,spatial_agreement=spatial,ndvi_statistics=ndvi,independent_evaluation=False,threshold_modified=False,limitations=['Full image includes training regions.','Weak labels are not independent ground truth.','Unknown regions excluded from agreement metrics.','AI-only detections require external validation.','Seasonal and agricultural changes may affect predictions.'])
    comparison=np.full(v.shape,255,np.uint8); comparison[v]=0; comparison[regions['ai_only_unfiltered']]=1; comparison[regions['ndvi_only_unfiltered']]=2; comparison[regions['overlap_unfiltered']]=3
    p=PROC_DIR/'ai_ndvi_comparison.tif'; save_geotiff(p,comparison,paths['ai'],nodata=255)
    if compare_grids(ref,grid_of(p)): fatal('Output grid mismatch')
    with rasterio.open(p) as src:
        if not np.array_equal(src.read(1),comparison) or not np.array_equal(src.read_masks(1)>0,v): fatal('Output read-back failed')
    fig,ax=plt.subplots(2,2,figsize=(15,11))
    def show(axis,x,colors,names,title):
        axis.imshow(x,cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(len(colors)+1)-.5,len(colors)),interpolation='nearest'); axis.set_title(title); axis.axis('off'); axis.legend(handles=[Patch(color=c,label=s) for c,s in zip(colors,names)],fontsize=8,loc='lower left')
    display=comparison.copy(); display[~v]=4
    show(ax[0,0],display,['#39734d','#f28e2b','#4285d4','#c62828','#999999'],['Neither','AI only','NDVI only','Both','Excluded'],'AI vs unfiltered NDVI candidates')
    u=np.full(v.shape,3,np.uint8); u[known]=0; u[unknown&~ai]=1; u[unknown&ai]=2
    show(ax[0,1],u,['#39734d','#bbbbbb','#e53935','#333333'],['Known weak labels','Unknown: non-loss','Unknown: loss','Excluded'],'Unknown reference regions')
    keys=['ai_loss','ndvi_unfiltered','ndvi_filtered','overlap_unfiltered','ai_only_unfiltered']; vals=[stats[k]['area_ha'] for k in keys]
    bars=ax[1,0].bar(['AI','NDVI raw','NDVI filtered','Overlap','AI only'],vals); ax[1,0].bar_label(bars,fmt='%.1f'); ax[1,0].set_ylim(0,max(vals+[1])*1.15); ax[1,0].set_ylabel('Area (ha)'); ax[1,0].tick_params(axis='x',rotation=20)
    for k,label in [('ai_only_unfiltered','AI only'),('overlap_unfiltered','Both')]:
        x=a['change'][regions[k]]
        if x.size: ax[1,1].hist(x,bins=np.linspace(-2,2,161),density=True,alpha=.55,label=label)
    ax[1,1].axvline(0,ls='--',color='black'); ax[1,1].axvline(-.2,ls=':',color='blue'); ax[1,1].set_xlabel('NDVI change'); ax[1,1].set_ylabel('Density')
    if regions['ai_only_unfiltered'].any() or regions['overlap_unfiltered'].any(): ax[1,1].legend()
    fig.suptitle('ForestWatch-AI | Comparative analysis'); fig.text(.5,.015,'Heuristic agreement is not confirmed deforestation.',ha='center'); fig.tight_layout(rect=[0,.04,1,.95]); fig.savefig(OUT_DIR/'ai_ndvi_comparison.png',dpi=160); plt.close(fig)
    with open(OUT_DIR/'ai_comparison_summary.json','w',encoding='utf-8') as f: json.dump(summary,f,indent=4,allow_nan=False)
    with open(OUT_DIR/'ai_comparison_statistics.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['region','pixels','area_ha','area_km2','percentage_of_valid_area']); w.writeheader(); w.writerows(dict(region=k,**s) for k,s in stats.items())
    for k,s in stats.items(): print(f"{k}: {s['pixels']:,} pixels | {s['area_ha']:.2f} ha")
    print('\nFULL-IMAGE WEAK LABEL AGREEMENT:',json.dumps(metrics,indent=2)); print('\nSPATIAL AGREEMENT:',json.dumps(spatial,indent=2)); print('\nAI-ONLY NDVI CHARACTERISTICS:',json.dumps(ndvi['ai_only_unfiltered'],indent=2)); print('RESULT: COMPARATIVE ANALYSIS PASSED')

if __name__=='__main__':
    main()
