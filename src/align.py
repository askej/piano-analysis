# Align transcribed notes to score MIDI by DTW on pitch sequences (chroma-free, exact pitch match cost)
import json, numpy as np, mido, os
base=os.path.expanduser('~/workspace/goals/haoning-junior-bach-2027/hidden_files/analysis')

def score_notes(repeats=1):
    mid=mido.MidiFile(f'{base}/bwv777.mid')
    notes=[]
    for ti,tr in enumerate(mid.tracks[1:],1):
        t=0; on={}
        for m in tr:
            t+=m.time
            if m.type=='note_on' and m.velocity>0:
                on.setdefault(m.note,[]).append(t)
            elif m.type in ('note_off',) or (m.type=='note_on' and m.velocity==0):
                if on.get(m.note):
                    s=on[m.note].pop(0)
                    notes.append(dict(tick=s, end=t, pitch=m.note, hand=ti))
    notes.sort(key=lambda n:(n['tick'],n['pitch']))
    if repeats==2:
        # repeat structure unknown; handled by caller segments
        pass
    return notes

def load_trans(name):
    with open(f'{base}/{name}.json') as f: notes=json.load(f)
    notes=[dict(onset=n['onset_time'], offset=n['offset_time'], pitch=n['midi_note'], vel=n['velocity']) for n in notes]
    notes.sort(key=lambda n:(n['onset'],n['pitch']))
    return notes

def dtw_align(score, perf):
    """DTW between score pitch seq and perf pitch seq. Returns list of (score_idx, perf_idx) matched pairs (diagonal steps)."""
    S=np.array([n['pitch'] for n in score]); P=np.array([n['pitch'] for n in perf])
    n,m=len(S),len(P)
    # cost matrix rows score, cols perf; banded DTW to keep feasible
    band=int(0.35*max(n,m))+50
    INF=1e9
    D=np.full((n+1,m+1),INF,dtype=np.float32); D[0,0]=0
    for i in range(1,n+1):
        jlo=max(1,int(i*m/n)-band); jhi=min(m,int(i*m/n)+band)
        si=S[i-1]
        row=D[i]; prev=D[i-1]
        for j in range(jlo,jhi+1):
            c=0.0 if si==P[j-1] else (0.6 if abs(int(si)-int(P[j-1]))==12 else 1.0)
            row[j]=c+min(prev[j-1],prev[j]+1.3,row[j-1]+1.3)
    # backtrack
    i,j=n,m; pairs=[]
    while i>0 and j>0:
        c=0.0 if S[i-1]==P[j-1] else (0.6 if abs(int(S[i-1])-int(P[j-1]))==12 else 1.0)
        diag=D[i-1,j-1]+c; up=D[i-1,j]+1.3; left=D[i,j-1]+1.3
        best=min(diag,up,left)
        if best==diag:
            pairs.append((i-1,j-1)); i-=1; j-=1
        elif best==up:
            i-=1
        else:
            j-=1
    pairs.reverse()
    return pairs

if __name__=='__main__':
    sc=score_notes()
    print('score notes',len(sc),'ticks',sc[-1]['tick'],'bars',sc[-1]['tick']/576)
    for name in ['haoning777','schiff777']:
        perf=load_trans(name)
        print(name,'perf notes',len(perf),'span',perf[0]['onset'],perf[-1]['onset'])
        pairs=dtw_align(sc,perf)
        exact=sum(1 for i,j in pairs if sc[i]['pitch']==perf[j]['pitch'])
        print(name,'pairs',len(pairs),'exact pitch',exact, f"{exact/len(pairs):.1%}")
        with open(f'{base}/{name}_align.json','w') as f: json.dump(pairs,f)
