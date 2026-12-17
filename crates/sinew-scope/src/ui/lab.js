// Evaluation workspace. No provider credentials, third party scripts or browser-side scoring.
function labDownload(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  const a = h("a", { href: url, download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function labPage(params) {
  const enc = encodeURIComponent;
  const [datasets, catalog] = await Promise.all([api("/api/datasets"), api("/api/playground/models")]);
  const previous = params.get("from") ? await api("/api/experiments/"+enc(params.get("from"))) : null;
  const config = previous?.metadata?.lab || {};
  const name = params.get("dataset") || config.dataset || datasets[0]?.name;
  const current = name ? (await api("/api/datasets/"+enc(name))).dataset : null;
  const dataset = previous?.metadata?.snapshot || current;
  const field = (label,node) => h("label",{class:"lab-field"},h("span",{},label),node);
  const input = (value,opts={}) => h("input",{value,...opts});
  const num = (value,min,max,step=1) => input(value,{type:"number",min,max,step});
  const group = (title,...children) => h("section",{class:"card lab-group"},h("h2",{},title),children);
  const sample = [
    ["refund","When will I get my money back?","5 days","5 days"],
    ["shipping","Is delivery free?","Yes","No"],
    ["support","Can I reach support on Sunday?","No","No"],
  ].map(([id,input,reference,output])=>({id,inputs:{input,output},reference,metadata:{split:"test"}}));
  const chooser = h("select",{onchange:e=>go("/lab",e.target.value?{dataset:e.target.value}:{new:"1"})},
    h("option",{value:""},"+ Create dataset"),datasets.map(d=>h("option",{value:d.name},d.name)));
  chooser.value=params.has("new")?"":name||"";
  const editing = !chooser.value || !!previous;
  const dsName=input(previous?name+" · "+Date.now():editing?"":name,{placeholder:"Dataset name"});
  let saved = editing ? null : current;
  let cases = previous ? dataset.examples : editing ? [] : dataset.examples;
  const editor=h("textarea",{rows:9,spellcheck:"false",placeholder:'{"id":"1","inputs":{"input":"2 + 2","output":"4"},"reference":"4"}'});
  const count=h("span",{class:"lab-count"});
  const status=h("div",{role:"status",class:"lab-status"});
  const fail=e=>{status.textContent=e.message;status.className="lab-status status-err";};
  const split=input(config.split||"",{placeholder:"All splits",list:"lab-splits"});
  const splits=h("datalist",{id:"lab-splits"});
  const runName=input(config.name?config.name+" · rerun":"Baseline");
  const reps=num(config.repetitions??1,1,10), concurrency=num(config.concurrency??4,1,8);
  const threshold=num(config.threshold??0.8,0.01,1,0.01);
  const model=input(config.model||"",{list:"lab-models",placeholder:"provider:model"});
  const judge=input(config.judge||"",{list:"lab-models",placeholder:"provider:model"});
  const target=h("select",{},h("option",{value:"recorded"},"Recorded outputs · offline"),h("option",{value:"live"},"Run a model"));
  target.value=config.model?"live":"recorded";
  const prompt=h("textarea",{rows:3},config.prompt||"{{input}}");
  const live=h("div",{class:"lab-stack"},field("Target model",model),field("Prompt · include {{input}}",prompt));
  const rubric=h("textarea",{rows:3},config.rubric||"Grade correctness against the reference, from 0 to 1.");
  const pattern=input(config.pattern||"",{placeholder:"Regular expression"});
  const path=input(config.path||"",{placeholder:"e.g. answer.city"});
  const tolerance=num(config.tolerance??0,0,1e12,.01);
  const metrics = [
    ["exact","Exact match"],["contains","Contains reference"],["number","Numeric tolerance",field("Absolute tolerance",tolerance)],
    ["field","JSON field",field("Field path",path)],["regex","Regular expression",field("Pattern",pattern)],
    ["privacy","PII & secret check"],["judge","LLM as judge",h("div",{class:"lab-stack"},field("Judge model",judge),field("Rubric",rubric))]
  ].map(([id,label,details])=>{
    const box=h("input",{type:"checkbox",checked:(config.metrics||["exact"]).includes(id)});
    return {id,box,details,node:h("div",{},h("label",{class:"lab-check"},box,label),details)};
  });
  const preview=h("div",{class:"lab-preview"});
  const budget=h("span",{class:"muted"});
  const action=h("button",{class:"primary",type:"submit"},"Run experiment");
  const stop=h("button",{type:"button"},"Cancel");
  let controller=null;
  function update(){
    const selected=cases.filter(x=>!split.value||x.metadata?.split===split.value);
    const n=selected.length*Number(reps.value);
    count.textContent=selected.length+" / "+cases.length+" examples";
    live.hidden=target.value!=="live";
    model.required=!live.hidden;
    metrics.forEach(({box,details})=>{if(details)details.hidden=!box.checked;});
    const calls=n*(Number(!live.hidden)+Number(metrics.at(-1).box.checked));
    budget.textContent=n+" evaluations · "+calls+" planned model calls"+(calls?" · provider charges may apply":" · local scoring");
    action.disabled=!!controller||!n||n>1000||!metrics.some(m=>m.box.checked);
    stop.hidden=!controller;
    preview.replaceChildren(...selected.slice(0,4).map((x,i)=>h("div",{},h("small",{},x.id||i+1),h("span",{},fmt.text(x.inputs?.input??x.inputs)),h("b",{},fmt.text(x.reference??"—")))));
  }
  function load(rows){
    cases=rows;
    editor.value=rows.map(r=>JSON.stringify(r)).join("\n");
    splits.replaceChildren(...[...new Set(rows.map(x=>x.metadata?.split).filter(Boolean))].map(value=>h("option",{value})));
    update();
  }
  function changed(){
    saved=null;
    if(datasets.some(d=>d.name===dsName.value))dsName.value+=" · "+Date.now();
    try{
      const raw=editor.value.trim();
      const rows=raw.startsWith("[")?JSON.parse(raw):raw.split("\n").filter(x=>x.trim()).map(x=>JSON.parse(x));
      if(!Array.isArray(rows)||rows.some(x=>!x||!("inputs" in x)))throw Error("Every row must include inputs.");
      cases=rows;status.textContent="";
    }catch(e){cases=[];fail(e);}
    update();
  }
  editor.oninput=changed;
  dsName.oninput=()=>{saved=null;};
  const file=h("input",{type:"file",accept:".json,.jsonl"});
  file.onchange=async()=>{if(file.files.length){editor.value=await file.files[0].text();changed();}};
  const demo=h("button",{type:"button",onclick:()=>{saved=null;dsName.value="Support · "+Date.now().toString().slice(-6);load(sample);status.textContent="";}},"Use sample");
  async function save(){
    if(saved)return saved.name;
    const datasetName=dsName.value.trim();
    if(!datasetName||!cases.length)throw Error("Enter a dataset name and valid examples.");
    const rows=cases.map((row,i)=>({...row,id:row.id||"case-"+(i+1)}));
    if(new Set(rows.map(x=>x.id)).size!==rows.length)throw Error("Use distinct example IDs.");
    const ds={name:datasetName,examples:rows,description:dataset?.description||""};
    await apiPost("/api/lab/datasets",ds);
    saved=ds;return ds.name;
  }
  const saveOnly=h("button",{type:"button",onclick:async()=>{try{go("/dataset/"+enc(await save()));}catch(e){fail(e);}}},"Save dataset");
  const form=h("form",{class:"lab"},
    h("div",{class:"page-head"},h("div",{},h("div",{class:"lab-eyebrow"},"SINEW  /  EVALUATION"),h("h1",{},"Experiment lab"),h("p",{class:"muted"},"Score saved answers or test a prompt against a dataset.")),h("a",{href:"#/experiments"},"Experiment history →")),
    h("datalist",{id:"lab-models"},catalog.models.map(m=>h("option",{value:m.spec}))),splits,
    h("div",{class:"lab-grid"},
      h("div",{class:"lab-stack"},
        group("01   Dataset",field("Source",chooser),field("Save as · edits create a new dataset",dsName),
          h("div",{class:"toolbar"},demo,saveOnly,h("button",{type:"button",onclick:()=>labDownload("examples.jsonl",editor.value)},"Export JSONL")),
          h("details",{open:editing},h("summary",{},"Edit or import JSON / JSONL"),file,field("One example per line",editor)),
          field("Filter by metadata.split",split),count,preview),
        group("02   Target",field("Answer source",target),live,h("small",{class:"muted"},"Recorded mode scores inputs.output. A live model receives inputs.input or the entire inputs value."))),
      h("div",{class:"lab-stack"},
        group("03   Evaluators",metrics.map(m=>m.node),field("Minimum score per metric",threshold)),
        group("04   Run settings",field("Experiment name",runName),h("div",{class:"lab-two"},field("Repetitions",reps),field("Concurrency",concurrency)),budget,
          h("small",{class:"muted"},"A judge receives inputs, answers and references. Reports retain a snapshot in SQLite."),
          h("div",{class:"toolbar"},action,stop),status))));
  form.oninput=update;
  stop.onclick=()=>controller?.abort();
  form.onsubmit=async e=>{
    e.preventDefault();
    const options={name:runName.value.trim(),model:live.hidden?"":model.value.trim(),prompt:live.hidden?"":prompt.value,
      metrics:metrics.filter(m=>m.box.checked).map(m=>m.id),threshold:+threshold.value,split:split.value,
      repetitions:+reps.value,concurrency:+concurrency.value,pattern:pattern.value,path:path.value,tolerance:+tolerance.value,
      judge:judge.value.trim(),rubric:rubric.value};
    controller=new AbortController();update();
    const fields=[...form.querySelectorAll("input,select,textarea,button")].filter(x=>x!==stop&&x!==action);
    fields.forEach(x=>x.disabled=true);
    status.className="lab-status";status.textContent="Evaluating…";
    try{
      options.dataset=await save();
      const result=await api("/api/evaluate",{method:"POST",body:options,signal:controller.signal});
      if(form.isConnected)go("/experiment/"+enc(result.id),previous?{baseline:previous.id}:{});
    }catch(err){fail(err.name==="AbortError"?Error("Request cancelled. Check history for completed runs."):err);}
    finally{controller=null;fields.forEach(x=>x.disabled=false);update();}
  };
  load(cases);
  return form;
}

function labGate(baseline,candidate){
  const score=h("input",{type:"number",min:0,max:1,step:0.01,value:0.8,required:true});
  const drop=h("input",{type:"number",min:0,max:1,step:0.01,value:0.05,required:true});
  const latency=h("input",{type:"number",min:1,step:1,value:5000,required:true});
  const result=h("div",{role:"status"});
  const check=h("button",{class:"primary",type:"submit"},"Check thresholds");
  const field=(label,input)=>h("label",{class:"lab-field"},label,input);
  const form=h("form",{class:"card pad section lab-stack"},
    h("strong",{},"Regression check · Eval lab"),
    h("div",{class:"muted small"},"Check every metric against the baseline. Both runs must have the same cases and evaluators."),
    h("div",{class:"toolbar"},field("Minimum mean score",score),field("Maximum mean drop",drop),field("Maximum p95 latency (ms)",latency),check),result);
  form.oninput=()=>result.replaceChildren();
  form.onsubmit=async e=>{
    e.preventDefault();
    const fields=[check,score,drop,latency];
    fields.forEach(x=>x.disabled=true);
    result.textContent="Checking…";
    try{
      const report=await apiPost("/api/evaluate/gate",{baseline,candidate,min_score:score.valueAsNumber,max_drop:drop.valueAsNumber,max_latency_ms:latency.valueAsNumber});
      result.replaceChildren(h("strong",{class:report.passed?"status-ok":"status-err"},report.passed?"Passed all thresholds":"Failed thresholds"),...report.failures.map(msg=>h("div",{},msg)));
    }catch(error){result.textContent=error.message;}
    finally{fields.forEach(x=>x.disabled=false);}
  };
  return form;
}
