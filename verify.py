"""Verify local files and compare all 44 turns with the original run."""
import hashlib
import json
from pathlib import Path
import torch
from chat import Chat, LABELS

root = Path(__file__).resolve().parent
for line in (root / 'SHA256SUMS').read_text().splitlines():
    digest, name = line.split('  ', 1)
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
        raise ValueError(name)
torch.set_num_threads(1)
torch.manual_seed(20261227)
examples = json.loads((root / 'examples.json').read_text(encoding='utf8'))
for tag in LABELS:
    bot = Chat(tag)
    count = sum(p.numel() for p in bot.model.parameters())
    if count != (1249536 if tag in 'HT' else 1126913):
        raise ValueError(count)
    if list(map(len, examples[tag])) != [7, 4]:
        raise ValueError(tag)
    for session in examples[tag]:
        bot.reset()
        for q, expected in session:
            actual = bot.reply(q)
            if actual != expected:
                raise ValueError((tag, q, expected, actual))
    print(tag, count, '11/11 OK')
