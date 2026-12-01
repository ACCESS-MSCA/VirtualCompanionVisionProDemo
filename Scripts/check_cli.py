#!/usr/bin/env python3
"""Offline entry-point checks against the compiled movio CLI; no provider credentials needed."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
root = Path(__file__).resolve().parents[1]
binary = sys.argv[1] if len(sys.argv) > 1 else str(root / 'Packages/MovioCLI/.build/debug/movio')
image = str(root / 'Documentation/movio-v03-pipeline.png')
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
print('5 CLI scenarios passed: required image, invalid image, unknown option, invalid mood, valid local-evidence output without vision.')
