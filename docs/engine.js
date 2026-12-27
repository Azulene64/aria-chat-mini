// ARIA H, causal CPU inference. Each head stores a 64 x 64 delta-rule state.
const vec = (n=256)=>new Float64Array(n)
const sigmoid=x=>1/(1+Math.exp(-x))
function norm(x,w,eps=1e-5){
  let s=0
  for(const a of x)s+=a*a
  const scale=1/Math.sqrt(s/x.length+eps)
  return x.map((a,i)=>a*scale*(w?w[i]:1))
}
function linear(w,x){
  const y=vec(w.length/x.length)
  for(let i=0,p=0;i<y.length;i++){
    let sum=0
    for(let j=0;j<x.length;j++)sum+=w[p++]*x[j]
    y[i]=sum
  }
  return y
}
function add(x,y){return x.map((v,i)=>v+y[i])}
function gelu(x){
  const t=1/(1+.3275911*Math.abs(x)/Math.SQRT2)
  const erfc=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-x*x/2)
  return x*(x<0?erfc:2-erfc)/2
}
function load(buffer){
  const n=new DataView(buffer).getUint32(0,true)
  const meta=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,8,n)))
  const weights={}
  for(const [k,v] of Object.entries(meta)){
    const [a,b]=v.data_offsets
    weights[k]=new Float32Array(buffer,8+n+a,(b-a)/4)
  }
  return weights
}
function context(w){
  const memory=vec(4*4096), conv=[], keys=[], values=[]
  const emb=w['emb.weight']
  function step(byte,last){
    const pos=keys.length,x=vec()
    for(let j=0;j<128;j++){
      const p=pos*10000**(-j/128)
      x[j]=emb[byte*256+j]+.015*Math.sin(p)
      x[j+128]=emb[byte*256+j+128]+.015*Math.cos(p)
    }
    let z=x
    for(let l=0;l<2;l++){
      const weight=k=>w['net.'+l+'.'+k+'.weight']
      const a=norm(z,weight('norm'))
      const proj=k=>linear(weight(k),a)
      let mix=vec()
      if(!l){
        conv.push([proj('q'),proj('k'),proj('v')])
        if(conv.length>4)conv.shift()
        const [q,k,v]=[0,1,2].map(c=>{
          const y=vec()
          for(let i=0;i<256;i++)for(let t=0;t<conv.length;t++)
            y[i]+=conv[t][c][i]*w['net.0.w'][i*4+4-conv.length+t]
          return y
        })
        const ab=proj('ab'),g=proj('g')
        for(let h=0;h<4;h++){
          const start=h*64, alpha=sigmoid(ab[h]),beta=sigmoid(ab[4+h])
          for(const r of [q,k]){
            let s=1e-6
            for(let i=start;i<start+64;i++)s+=r[i]*r[i]
            const den=Math.sqrt(s)
            for(let i=start;i<start+64;i++)r[i]/=den
          }
          const u=vec(64)
          for(let i=start;i<start+64;i++)for(let j=0;j<64;j++)
            u[j]+=k[i]*(memory[i*64+j]*=alpha)
          for(let j=0;j<64;j++)u[j]=beta*(v[start+j]-u[j])
          for(let i=start;i<start+64;i++)for(let j=0;j<64;j++)
            mix[start+j]+=q[i]*(memory[i*64+j]+=k[i]*u[j])
          mix.set(norm(mix.subarray(start,start+64),null),start)
        }
        mix=mix.map((m,i)=>m*g[i]*sigmoid(g[i]))
      }else{
        keys.push(proj('k'));values.push(proj('v'))
        if(!last)return
        const q=proj('q')
        for(let offset=0;offset<256;offset+=64){
          const scores=keys.map(k=>{
            let s=0
            for(let j=offset;j<offset+64;j++)s+=k[j]*q[j]
            return s/8
          })
          const max=Math.max(...scores), probs=scores.map(s=>Math.exp(s-max))
          const den=probs.reduce((a,b)=>a+b)
          probs.forEach((p,t)=>{
            for(let i=offset;i<offset+64;i++)mix[i]+=p/den*values[t][i]
          })
        }
      }
      z=add(z,linear(weight('o'),mix))
      z=add(z,linear(weight('ff.2'),linear(weight('ff.0'),norm(z,weight('post'))).map(gelu)))
    }
    const logits=linear(emb,norm(z,w['net.2.weight']))
    return logits.indexOf(Math.max(...logits))
  }
  return step
}
function reply(w,history,q){
  const prompt=history.map(([u,a])=>'「'+u+'」\n「'+a+'」\n').join('')+'「'+q+'」\n「'
  const bytes=Array.from(new TextEncoder().encode(prompt).slice(-256)),out=[]
  let step,b
  for(let i=0;i<96;i++){
    if(!step||bytes.length>256){
      step=context(w)
      for(let j=Math.max(0,bytes.length-256);j<bytes.length;j++)b=step(bytes[j],j===bytes.length-1)
    }else b=step(bytes.at(-1),true)
    if(b===10)break
    bytes.push(b);out.push(b)
    if(b===141&&out.at(-2)===128&&out.at(-3)===227){out.splice(-3);break}
  }
  return new TextDecoder().decode(Uint8Array.from(out))
}
if(typeof module!=='undefined')module.exports={load,reply}
