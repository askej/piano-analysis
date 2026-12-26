import json, os, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from align import score_notes, load_trans, dtw_align
base=os.path.expanduser('~/workspace/goals/haoning-junior-bach-2027/hidden_files/analysis')
outdir=os.path.expanduser('~/workspace/goals/haoning-junior-bach-2027/files/analysis')
os.makedirs(outdir,exist_ok=True)
BAR=576; NB=62

def expanded_score():
    sc=score_notes()
    seq=[]; offset=0
    for (lo,hi) in [(1,20),(1,20),(21,62),(21,62)]:
        for n in sc:
            bar=n['tick']//BAR+1
            if lo<=bar<=hi:
                m=dict(n); m['bar']=bar; m['etick']=offset+(n['tick']-(lo-1)*BAR); m['eend']=offset+(n['end']-(lo-1)*BAR)
                seq.append(m)
        offset+=(hi-lo+1)*BAR
    seq.sort(key=lambda n:(n['etick'],n['pitch']))
    return seq

def plain_score():
    sc=score_notes()
    for n in sc:
        n['bar']=n['tick']//BAR+1; n['etick']=n['tick']; n['eend']=n['end']
    return sc

def analyze(name, score, total_bars_played):
    perf=load_trans(name)
    pairs=dtw_align(score,perf)
    exact=[(i,j) for i,j in pairs if score[i]['pitch']==perf[j]['pitch']]
    print(name,'perf',len(perf),'score',len(score),'pairs',len(pairs),'exact',len(exact),f"{len(exact)/len(pairs):.1%}")
    ticks=np.array([score[i]['etick'] for i,j in exact],float)
    times=np.array([perf[j]['onset'] for i,j in exact],float)
    # enforce monotonic via cumulative max on sorted ticks (already sorted)
    times_mono=np.maximum.accumulate(times)
    # bar boundary times: interpolate tick->time; boundary k at tick k*BAR, k=0..total
    bounds=np.arange(total_bars_played+1)*BAR
    btimes=np.interp(bounds,ticks,times_mono)
    # first boundary may extrapolate flat; adjust using first notes: keep as is, note uncertainty
    bar_dur=np.diff(btimes)
    # map played bar index -> score bar
    if total_bars_played==124:
        played_bars=list(range(1,21))+list(range(1,21))+list(range(21,63))+list(range(21,63))
    else:
        played_bars=list(range(1,63))
    # per score-bar duration: average passes
    per_bar={}
    for pb,d,t0 in zip(played_bars,bar_dur,btimes[:-1]):
        per_bar.setdefault(pb,[]).append((d,t0))
    bar_dur_avg=np.array([np.mean([d for d,_ in per_bar[b]]) for b in range(1,63)])
    bar_start_first=np.array([per_bar[b][0][1] for b in range(1,63)])
    # dynamics per bar from matched velocities
    vel_by_bar={}
    for i,j in exact:
        vel_by_bar.setdefault(score[i]['bar'],[]).append(perf[j]['vel'])
    vel_bar=np.array([np.median(vel_by_bar.get(b,[np.nan])) for b in range(1,63)])
    # hand balance
    hv={1:[],2:[]}
    for i,j in exact: hv[score[i]['hand']].append(perf[j]['vel'])
    # synchrony: same etick, both hands matched
    from collections import defaultdict
    by_tick=defaultdict(dict)
    for i,j in exact:
        by_tick[score[i]['etick']][score[i]['hand']]=perf[j]['onset']
    sync=[v[1]-v[2] for v in by_tick.values() if 1 in v and 2 in v]
    # articulation: perf duration / score duration(sec via local bar dur)
    artic=[]
    for i,j in exact:
        sd=(score[i]['eend']-score[i]['etick'])/BAR*bar_dur_avg[score[i]['bar']-1]
        if sd>0.05:
            artic.append((perf[j]['offset']-perf[j]['onset'])/sd)
    res=dict(name=name,perf_notes=len(perf),exact=len(exact),pairs=len(pairs),
             first_onset=float(perf[0]['onset']),last_onset=float(perf[-1]['onset']),
             bar_dur=bar_dur_avg.tolist(),bar_start=bar_start_first.tolist(),vel_bar=vel_bar.tolist(),
             hand_vel={str(k):float(np.median(v)) for k,v in hv.items()},
             hand_vel_mean={str(k):float(np.mean(v)) for k,v in hv.items()},
             sync_ms=dict(n=len(sync),median=float(np.median(sync)*1000),mad=float(np.median(np.abs(np.array(sync)-np.median(sync)))*1000),
                          p90_abs=float(np.percentile(np.abs(sync),90)*1000)),
             artic=dict(n=len(artic),median=float(np.median(artic)),p25=float(np.percentile(artic,25)),p75=float(np.percentile(artic,75))),
             vel_all=dict(median=float(np.median([perf[j]['vel'] for i,j in exact])),
                          p10=float(np.percentile([perf[j]['vel'] for i,j in exact],10)),
                          p90=float(np.percentile([perf[j]['vel'] for i,j in exact],90))))
    return res

h=analyze('haoning777',plain_score(),62)
s=analyze('schiff777',expanded_score(),124)
json.dump({'haoning':h,'schiff':s},open(f'{base}/results.json','w'),indent=1)

hb=np.array(h['bar_dur']); sb=np.array(s['bar_dur'])
print('Haoning median bar',np.median(hb),'mean',hb.mean(),'total est',hb.sum())
print('Schiff median bar',np.median(sb),'mean',sb.mean())
print('tempo ratio H/S bar dur',np.median(hb)/np.median(sb))
# relative tempo deviation: (h/median_h)/(s/median_s) ; >1 means H slower relative
rel=(hb/np.median(hb))/(sb/np.median(sb))
order=np.argsort(-np.abs(np.log(rel)))
print('biggest relative deviations bar, rel, Hdur, Sdur, Hstart')
for b in order[:12]:
    print(b+1,round(float(rel[b]),3),round(float(hb[b]),2),round(float(sb[b]),2),round(float(h['bar_start'][b]),1))
print('H vel',h['vel_all'],h['hand_vel'],h['sync_ms'],h['artic'])
print('S vel',s['vel_all'],s['hand_vel'],s['sync_ms'],s['artic'])
hv=np.array(h['vel_bar']); sv=np.array(s['vel_bar'])
print('vel bar corr',np.corrcoef(hv,sv)[0,1])
print('H vel bar min/max bars',np.nanargmin(hv)+1,np.nanmin(hv),np.nanargmax(hv)+1,np.nanmax(hv))
print('S vel bar min/max bars',np.nanargmin(sv)+1,np.nanmin(sv),np.nanargmax(sv)+1,np.nanmax(sv))

# smoothing for charts (3-bar median)
def smooth(x):
    return np.array([np.median(x[max(0,i-1):i+2]) for i in range(len(x))])
bars=np.arange(1,63)
plt.figure(figsize=(11,4.2))
plt.plot(bars,100*smooth(hb)/np.median(hb),label='Haoning',lw=2)
plt.plot(bars,100*smooth(sb)/np.median(sb),label='Schiff (avg of repeats)',lw=2)
plt.axhline(100,color='gray',lw=0.8,ls='--')
plt.axvline(20.5,color='gray',lw=0.8,ls=':')
plt.xlabel('Bar'); plt.ylabel('Bar duration (% of own median)\nhigher = slower')
plt.title('BWV 777 tempo curve by bar (normalized, 3-bar median)')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(f'{outdir}/bwv777-tempo-curve.png',dpi=200); plt.close()

plt.figure(figsize=(11,4.2))
plt.plot(bars,100*smooth(hv)/np.nanmedian(hv),label='Haoning',lw=2)
plt.plot(bars,100*smooth(sv)/np.nanmedian(sv),label='Schiff (avg of repeats)',lw=2)
plt.axhline(100,color='gray',lw=0.8,ls='--')
plt.axvline(20.5,color='gray',lw=0.8,ls=':')
plt.xlabel('Bar'); plt.ylabel('Median note velocity (% of own median)')
plt.title('BWV 777 dynamics curve by bar (normalized, 3-bar median)')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(f'{outdir}/bwv777-dynamics-curve.png',dpi=200); plt.close()
print('charts saved',outdir)
