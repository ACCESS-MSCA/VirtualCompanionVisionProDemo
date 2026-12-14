#!/usr/bin/env python3
"""Offline entry-point checks against the compiled movio CLI; no provider credentials needed."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
root = Path(__file__).resolve().parents[1]
binary = sys.argv[1] if len(sys.argv) > 1 else str(root / 'Packages/MovioCLI/.build/debug/movio')
image = str(root / 'Documentation/movio-v02-pipeline.png')
base = ['--image', image, '--prompt', 'Who wrote this play?', '--demo',
        '--knowledge', str(root / 'Evaluation/play-fixture.json')]
def invoke(args):
    return subprocess.run([binary, *args], text=True, capture_output=True, timeout=30)
assert invoke(['--prompt', 'Who wrote this play?', '--demo']).returncode == 1
with tempfile.TemporaryDirectory() as directory:
    bad = Path(directory) / 'not-an-image.txt'
    bad.write_text('This is not an image')
    assert invoke(['--image', str(bad), '--prompt', 'Hello', '--demo']).returncode == 1
assert invoke(base + ['--unexpected']).returncode == 1
assert invoke(base + ['--mood', 'invented']).returncode == 1
result = invoke(base + ['--mood', 'happy'])
assert result.returncode == 0, result.stderr
output = json.loads(result.stdout)
assert output['userMood'] == 'happy' and 'Manual' in output['moodBasis']
assert output['text'] and not output['exhausted']
assert [entry['tool'] for entry in output['trace']] == ['search_play_knowledge']
assert output['evidence'][0]['reference'].startswith('local:')
with tempfile.TemporaryDirectory() as directory:
    trace = Path(directory) / 'trace.jsonl'
    result = invoke(base + ['--mood', 'off', '--trace-jsonl', str(trace)])
    assert result.returncode == 0, result.stderr
    answer = json.loads(result.stdout)
    sample = json.loads(trace.read_text())
    assert answer['turnID'] == sample['turn_id']
    assert sample['executed_evidence_tools'] == ['search_play_knowledge']
    assert sample['provider_call_counts']['super_vl'] == 0
    assert 'text' not in sample and 'arguments' not in trace.read_text()
    bad = Path(directory) / 'bad.png'
    bad.write_text('Not a PNG')
    result = invoke(['--image', str(bad), '--prompt', 'Hello', '--demo', '--trace-jsonl', str(trace)])
    assert result.returncode == 1 and not result.stdout
    samples = [json.loads(line) for line in trace.read_text().splitlines()]
    assert len(samples) == 2 and samples[0]['turn_id'] != samples[1]['turn_id']
    assert samples[1]['status'] != 'completed'
print('7 CLI scenarios passed: required image, invalid image, unknown option, invalid mood, valid local evidence without vision, linked trace, and failed-turn export.')
