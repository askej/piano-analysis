# Piano Performance Analysis

Compare a student's piano recording against a master reference recording,
quantifying performance details that are hard to hear:

- Tempo curve per bar (where it rushes / drags vs. reference)
- Dynamics curve and dynamic range, phrase arch shape
- Two-hand balance (treble vs. bass velocity)
- Hand synchrony (onset offsets in ms)
- Articulation (note duration vs. inter-onset interval)

Pipeline: audio -> piano transcription (note events) -> score alignment
-> per-bar features -> overlay charts + numeric report.

First use case: Haoning's Junior Bach Invention No. 6 (BWV 777) vs.
master reference, Dec 2026. Recording replacement deadline 2027-01-10.

Status: proof-of-concept run in progress; pipeline scripts land here
once the method is verified end to end.
