import librosa, json, os, sys, torch
_orig_load=torch.load
torch.load=lambda *a, **k: _orig_load(*a, **{**k,'weights_only':False})
from piano_transcription_inference import PianoTranscription, sample_rate

base = os.path.expanduser('~/workspace/goals/haoning-junior-bach-2027')
jobs = {
 'haoning777': f'{base}/files/5134WangB.mp3',
 'schiff777': f'{base}/hidden_files/analysis/schiff777.mp3',
 'haoning775': f'{base}/files/5134WangA.mp3',
}
tr = PianoTranscription(device='cpu')
for name, path in jobs.items():
    out = f'{base}/hidden_files/analysis/{name}.json'
    if os.path.exists(out):
        print(name, 'exists'); continue
    audio, _ = librosa.load(path, sr=sample_rate, mono=True)
    print(name, 'audio sec', len(audio)/sample_rate, flush=True)
    result = tr.transcribe(audio, None)
    notes = result['est_note_events']
    with open(out,'w') as f: json.dump([{k:(float(v) if hasattr(v,'item') else v) for k,v in n.items()} for n in notes],f)
    print(name, 'notes', len(notes), flush=True)
