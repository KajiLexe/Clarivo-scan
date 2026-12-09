/* Clarivo AI Page Fix: PaddlePaddle UVDoc (Apache-2.0), browser-only CPU inference. */
const MODEL_URL='https://huggingface.co/PaddlePaddle/UVDoc_onnx/resolve/3bcf535371727d11e783101f79a504c68848aae3/inference.onnx';
const MODEL_HASH='54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6';
const RUNTIME='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/';
const progress=message=>self.postMessage({type:'progress',message});
async function modelBytes(){
  let cache;try{cache=await caches.open('clarivo-uvdoc-v1');}catch{}
  let response=await cache?.match(MODEL_URL);
  if(!response){
    progress('Downloading AI model (32 MB)…');
    response=await fetch(MODEL_URL,{credentials:'omit'});
    if(!response.ok)throw Error('The AI model could not be downloaded. Check your connection and try again.');
    const copy=response.clone();if(cache)cache.put(MODEL_URL,copy).catch(()=>{});
  }else progress('Loading AI model…');
  const bytes=await response.arrayBuffer();
  const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(n=>n.toString(16).padStart(2,'0')).join('');
  if(hash!==MODEL_HASH){await cache?.delete(MODEL_URL);throw Error('The AI model download was incomplete. Please try again.');}
  return bytes;
}
self.onmessage=async({data})=>{
  let session,input,result;
  try{
    const {width,height,rgba}=data;
    if(!Number.isInteger(width)||!Number.isInteger(height)||width<2||height<2||width*height>3240000||rgba.byteLength!==width*height*4)throw Error('This page is too large. Try a smaller photo.');
    progress('Loading AI engine…');
    importScripts(RUNTIME+'ort.wasm.min.js');
    ort.env.wasm.wasmPaths=RUNTIME;ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;
    session=await ort.InferenceSession.create(await modelBytes(),{executionProviders:['wasm'],graphOptimizationLevel:'all'});
    const source=new Uint8ClampedArray(rgba),area=width*height,planes=new Float32Array(area*3);
    // Official model consumes BGR / 255 and returns BGR, both NCHW.
    for(let i=0;i<area;i++){planes[i]=source[i*4+2]/255;planes[area+i]=source[i*4+1]/255;planes[area*2+i]=source[i*4]/255;}
    input=new ort.Tensor('float32',planes,[1,3,height,width]);
    progress('Straightening page edges…');
    result=await session.run({[session.inputNames[0]]:input});
    const output=result[session.outputNames[0]],dims=output.dims;
    if(dims.length!==4||dims[1]!==3||dims[2]!==height||dims[3]!==width)throw Error('The AI returned an invalid page. Your original is unchanged.');
    const values=output.data,pixels=new Uint8ClampedArray(area*4);
    for(let i=0;i<area;i++){pixels[i*4]=Math.round(values[area*2+i]*255);pixels[i*4+1]=Math.round(values[area+i]*255);pixels[i*4+2]=Math.round(values[i]*255);pixels[i*4+3]=255;}
    self.postMessage({type:'result',width,height,rgba:pixels.buffer},[pixels.buffer]);
  }catch(error){self.postMessage({type:'error',message:error.message||'AI Page Fix could not finish. Your original is unchanged.'});}
  finally{input?.dispose();if(result)Object.values(result).forEach(t=>t.dispose());await session?.release();}
};
