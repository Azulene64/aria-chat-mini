import re
import time
import torch as t

def prompt(turns,q):
    return ''.join('「'+x+'」\n「'+y+'」\n' for x,y in turns)+'「'+q+'」\n「'
def ledger(utterances):
    # User text only. Last matching declaration wins. Never read assistant or target.
    values={}
    for x in utterances:
        for clause in re.split('[。！!\n]',x):
            if re.search('やめ|撤回|取り消|取消|まま|変えない|冗談|仮に',clause):continue
            for k,pat in enumerate([r'(?:名前|なまえ|呼び名|私|僕|ぼく|わたし)(?:は|を|が|：|って)\s*([ァ-ヴー]{1,7})',r'(?:好きな食べ物|好物|大好物|好きな果物|好きなの)(?:は|を|が|：|って)\s*([ァ-ヴー]{1,7})']):
                for match in re.finditer(pat,clause):
                    if clause[match.end():].startswith(('が好き','を食べ','は嫌')):continue
                    values[k]=match[1]
            f=re.search('([ァ-ヴー]{1,7})(?:が|の方が|が一番|がいちばん)好き',clause)
            if f:values[1]=f[1]
            m=re.search('([ァ-ヴー]{1,7})と(?:呼んで|いいます|申します)',clause)
            if m:values[0]=m[1]
    return values
def records(r):
    values=ledger([u for u,_ in r.get('turns',[])]+[r['q']])
    return [[65,97+k,b,48+i] for k,v in sorted(values.items()) for i,b in enumerate(v.encode())][:16]
@t.inference_mode()
def answer(net,r,use_slots=False):
    p=prompt(r.get('turns',[]),r['q']).encode()
    rc=records(r) if use_slots else []
    if rc: rec=t.tensor([rc],dtype=t.long)
    a=bytearray()
    stop='cap'
    st=time.perf_counter()
    for _ in range(96):
        inp=(p+a)[-256:]
        x=t.tensor([list(inp)],dtype=t.long)
        if rc:
            mask=(t.arange(len(inp))>=len(inp)-1-len(a))[None,:,None].expand(1,-1,len(rc))
            logits=net(x,(rec,mask))
        else:logits=net(x)
        b=int(logits[0,-1].argmax())
        a.append(b)
        if b==10:stop='lf';break
        if a.endswith('」'.encode()):stop='quote';break
    out=bytes(a).decode(errors='replace')
    info=dict(reply=out.removesuffix('」').removesuffix('\n'),raw=a.hex(),bytes=len(a),stop=stop,
        seconds=time.perf_counter()-st,prompt_len=len(p),slots=rc,utf8=('�' not in out))
    return info
