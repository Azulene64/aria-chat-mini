"""ARIA v0.1 · local CPU inference."""
import argparse
from pathlib import Path
import torch
from safetensors.torch import load_file
from models import build
from net23 import network
from generate import answer

ROOT = Path(__file__).resolve().parent
LABELS = {'H': 'ARIA H', 'S': 'EH2-S', 'L': 'EH2-S＋台帳', 'T': 'Transformer'}


class Chat:
    def __init__(self, tag='H'):
        self.tag = tag
        self.history = []
        if tag not in LABELS:
            raise ValueError(tag)
        self.model = build('Transformer') if tag == 'T' else network('S' if tag == 'L' else tag)
        self.model.load_state_dict(load_file(str(ROOT / 'weights' / f'{tag}.safetensors')))
        self.model.eval()

    def reply(self, text):
        result = answer(self.model, {'q': text, 'turns': self.history}, self.tag == 'L')
        self.history.append((text, result['reply']))
        return result['reply']

    def reset(self):
        self.history.clear()


def main():
    parser = argparse.ArgumentParser(description='ARIA 日本語会話')
    parser.add_argument('--model', choices=[*LABELS, 'all'], default='H')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20261227)
    bots = [Chat(k) for k in (LABELS if args.model == 'all' else [args.model])]
    print('ARIA  /reset で履歴消去  /quit で終了')
    while True:
        try:
            line = input('あなた > ')
        except (EOFError, KeyboardInterrupt):
            break
        if line == '/quit':
            break
        if line == '/reset':
            for bot in bots:
                bot.reset()
            print('履歴を消去しました。')
        elif line:
            for bot in bots:
                print(LABELS[bot.tag], '>', bot.reply(line))


if __name__ == '__main__':
    main()
