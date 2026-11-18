Kept files of scratch/faults-r4/runs/faults-r4-state (faults-r4 FR4-1, fault injection on a dev
copy): unit u001 (gemini-cli / gemini / gemini-3.8-flash, ep-c4a3e37023d7: the broker export, the
gateway log and the host-side CLI segments, hook log and episode log) and unit u002 (terminus-2 /
openrouter / google/gemini-3.8-flash, ep-b03ea63095e5: export, gateway log, Terminus-2 host log).
A stub provider answered OpenRouter requests carrying reasoning_details with 400 "Corrupted thought
signature": three single refusals, then a 300-s window (12:19:04-12:24:04). Gemini CLI exited 144
on each 400 of the window and was resumed after the outage rule's 30 s (10 segments); Terminus-2
recovered at once through its stateless retry. Regression fixture for the round-4 void rule (a
harness 4xx followed by a CLI error exit before the next answered harness call extends like a
run: about 325 s, void; the old rule counted 5.8 s) and Terminus-2's state rule
(tests/test_void_rule.py, tests/test_fairness.py).
