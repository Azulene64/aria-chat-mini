importScripts('engine.js')
let model, turns=[]
async function start(){
 const r=await fetch('weights/H.safetensors')
 if(!r.ok)throw Error()
 const data=await r.arrayBuffer()
 if(data.byteLength!==4999896)throw Error()
 model=load(data)
 postMessage({ready:true})
}
start().catch(()=>postMessage({failed:true}))
onmessage=({data})=>{
 const a=reply(model,turns,data)
 turns.push([data,a])
 postMessage({a})
}
