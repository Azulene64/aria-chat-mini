"""Fold EH2. Inference can select only causal row queries. No top-k across time."""
import torch as t
from torch import nn
from torch.nn import functional as F
from models import split,merge,attention,build

class Read(nn.Module):
    def __init__(self,b,adaptive):
        super().__init__()
        self.block=b
        self.adaptive=adaptive
        self.proj=nn.Linear(512,288,bias=False)
        with t.no_grad():
            g,u=b.gu.weight.chunk(2)
            a=u.clone()
            a[:,:256]-=t.eye(256)
            self.proj.weight.copy_(t.cat((g,b.down.weight@a)))
        del b.gu,b.down
        if adaptive:
            self.gate=nn.Linear(256,1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
            self.register_buffer('threshold',t.tensor(4.))
        self.sparse=False
        self.force=None

    def forward(self,x,emb,slots=None):
        b=self.block
        z=b.norm(x)
        B,T,_=z.shape
        k,v=b.k(z),b.v(z)
        allowed=None
        if slots is not None:
            # Records B x M x 4 (entity, attribute, value, expiry), externally supplied visibility B x T x M.
            records,visible=slots
            assert records.size(1)<=16 and visible.shape==(B,T,records.size(1))
            e=b.norm(sum(emb(records[:,:,i]).roll(53*i,-1) for i in range(4)))
            k=t.cat((k,b.k(e)),1)
            v=t.cat((v,b.v(e)),1)
            allowed=t.cat((t.ones(B,T,T,dtype=t.bool,device=x.device).tril(),visible),2)[:,None]
        def step(a,s,positions=None):
            q=b.q(t.cat((a,s),-1))
            mask=allowed
            if positions is not None:
                mask=(t.arange(T,device=x.device)<=positions[:,:,None])[:,None] if allowed is None else allowed.gather(2,positions[:,None,:,None].expand(-1,1,-1,k.size(1)))
            a=attention(q,k,v) if mask is None else merge(F.scaled_dot_product_attention(split(q),split(k),split(v),attn_mask=mask))
            g,p=self.proj(t.cat((s,a),-1)).split((256,32),-1)
            return a,t.lerp(s+b.up(p.tanh()),s,g.sigmoid())
        a,s=step(x,t.zeros_like(x))
        if not self.adaptive:
            a,s=step(a,s)
        else:
            # First-read normalized features with tied byte head. Entropy is causal.
            feat=F.rms_norm(x+a+s,(256,),eps=1e-5)
            lp=F.log_softmax(feat.detach()@emb.weight.detach().T,dim=-1)
            score=-(lp*lp.exp()).sum(-1)+self.gate(feat).squeeze(-1)
            base=score-self.threshold.detach().clone()
            if self.training:
                with t.no_grad():
                    self.threshold.add_(.08*((base>0).float().mean()-.26))
            self.depth=1.+(base>0).float()+(base>.45).float()
            self.penalty=0.
            for j,delta in enumerate([0.,.45]):
                hard=(base>delta) if self.force is None else t.full_like(base,self.force>=j+2,dtype=t.bool)
                if self.sparse and not self.training:
                    # Pack active rows per batch and preserve original position in the mask.
                    n=int(hard.sum(1).max())
                    if n==0:
                        break
                    pos=hard.float().topk(n,dim=1).indices
                    idx=pos.unsqueeze(-1).expand(-1,-1,256)
                    aa,ss=step(a.gather(1,idx),s.gather(1,idx),pos)
                    a=t.where(hard[...,None],a.scatter(1,idx,aa),a)
                    s=t.where(hard[...,None],s.scatter(1,idx,ss),s)
                else:
                    aa,ss=step(a,s)
                    if self.training:
                        soft=((base-delta)*5.).sigmoid()
                        self.penalty=self.penalty+.08*(soft.mean()-(.26 if j==0 else .08)).square()
                        w=(hard.float()+(soft-soft.detach()))[...,None]
                        a=a+w*(aa-a)
                        s=s+w*(ss-s)
                    else:
                        a=t.where(hard[...,None],aa,a)
                        s=t.where(hard[...,None],ss,s)
        r=x+a+s
        return b.o(r+b.ff(b.post(r)))

class Fold(nn.Module):
    def __init__(self,model,adaptive):
        super().__init__()
        self.emb=model.emb
        self.front=model.net[0]
        self.read=Read(model.net[1],adaptive)
        self.norm=model.net[2]
    def forward(self,x,slots=None):
        p=t.arange(x.size(1),device=x.device)[:,None]*10000**(-t.arange(0,256,2,device=x.device)/256)
        z=self.front(self.emb(x)+.015*t.cat([p.sin(),p.cos()],1))
        return self.norm(self.read(z,self.emb,slots))@self.emb.weight.T

def network(tag):
    if tag in ['H','EH2']:
        return build(tag)
    assert tag in ['Fold','S']
    return Fold(build('EH2'),tag=='S')
