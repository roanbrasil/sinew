// Studio is a sandbox. Only the host can install a trusted policy.
async function domainPage() {
  const example = await api("/api/domains/example");
  const format = value => JSON.stringify(value,null,2);
  const editor = h("textarea",{rows:20,spellcheck:"false","aria-label":"Domain map JSON"},format(example));
  const source = h("details",{class:"card pad"},h("summary",{},"Edit domain map · JSON"),editor);
  const field = (title,control) => h("label",{class:"lab-field"},title,control);
  const agent = h("select",{}), tool = h("select",{});
  const tenant = h("input",{}), args = h("textarea",{rows:4,spellcheck:"false"},format({amount_cents:2500}));
  const output = h("div",{role:"status",class:"domain-result"});
  const nodes = h("div",{class:"domain-nodes"});
  const routes = h("div",{class:"domain-routes"});
  const info = h("div",{class:"muted"});
  const note = h("div",{role:"alert",class:"status-err"});
  const simulate = h("button",{class:"primary",type:"submit"},"Simulate call");
  let map, revision=0;
  function clear(){
    revision++;
    output.className="domain-result";
    output.textContent="Preview only · no tool will run";
  }
  function select(node,values) {
    node.replaceChildren(...values.map(value=>h("option",{value},value)));
  }
  function apply(m) {
    map=m;
    clear();
    note.textContent="";
    editor.value=format(m);
    source.open=false;
    const agents=m.contexts.flatMap(c=>c.agents);
    const tools=m.contexts.flatMap(c=>c.tools.map(t=>c.id+"."+t));
    info.textContent=m.tenant+"  /  "+m.contexts.length+" contexts  /  "+agents.length+" agents  /  "+m.contracts.length+" contracts";
    tenant.value=m.tenant;
    select(agent,agents);
    select(tool,tools);
    simulate.disabled=!agents.length||!tools.length;
    const owners=new Map();
    nodes.replaceChildren(...m.contexts.map((c,i)=>{
      c.agents.forEach(a=>owners.set(a,c.id));
      return h("article",{class:"card pad",style:{borderTop:"3px solid var(--chart-"+(i%4+1)+")"}},
        h("div",{class:"muted small"},c.owner),h("h2",{},c.id),
        h("div",{class:"section-title"},"Agents"),h("div",{class:"toolbar"},c.agents.length?c.agents.map(a=>h("button",{type:"button",onclick:()=>{agent.value=a;clear();}},a)):"None"),
        h("div",{class:"section-title"},"Owned tools"),h("div",{class:"toolbar"},c.tools.length?c.tools.map(t=>h("code",{},t)):"None"));
    }));
    routes.replaceChildren(...m.contracts.map(g=>h("button",{type:"button",onclick:()=>{agent.value=g.agent;tool.value=g.tool;clear();}},
      h("span",{},h("small",{class:"muted"},owners.get(g.agent)+" / "),g.agent),
      h("span",{},"→ "+g.tool),h("span",{class:"tag"},g.mode==="ask"?"Review":"Allow"),
      h("small",{class:"muted"},g.max_cents?g.max_cents+"¢ max":""))));
    if (!m.contracts.length) routes.textContent="No grants. Every tool call is denied.";
    const first=m.contracts.find(g=>g.mode==="ask")||m.contracts[0];
    if(first){agent.value=first.agent;tool.value=first.tool;}
  }
  const form=h("form",{class:"card pad lab-stack"},h("h2",{},"Test a boundary"),
    field("Tenant",tenant),field("Agent",agent),field("Target tool",tool),field("Arguments · JSON",args),simulate,output);
  form.oninput=clear;
  form.onsubmit=async event=>{
    event.preventDefault();
    clear();
    const seq=revision;
    try {
      const call={tenant:tenant.value,agent:agent.value,tool:tool.value,arguments:JSON.parse(args.value)};
      const {verdict:v}=await apiPost("/api/domains/preview",{map,call});
      if(seq!==revision)return;
      output.className="domain-result domain-"+v.decision;
      output.replaceChildren(h("strong",{},({allow:"Allowed",ask:"Review required",deny:"Blocked"})[v.decision]),
        h("div",{},v.reason||"The contract allows this request."));
    } catch(e) {if(seq===revision)output.textContent=e.message;}
  };
  editor.oninput=()=>{clear();simulate.disabled=true;note.textContent="Apply your changes before testing. The map below shows the last validated version.";};
  source.append(h("button",{type:"button",onclick:async()=>{
    const seq=++revision;
    try{
      const res=await apiPost("/api/domains/preview",{map:JSON.parse(editor.value)});
      if(seq===revision)apply(res.map);
    }catch(e){if(seq===revision)note.textContent=e.message;}
  }},"Validate and apply"),note);
  apply(example);
  return h("div",{class:"domain-studio"},
    h("div",{class:"page-head"},h("div",{},h("h1",{},"Domain Studio"),info),
      h("div",{class:"toolbar"},h("button",{onclick:()=>apply(example)},"Reset example"),
      h("button",{onclick:()=>labDownload("domain-map.json",format(map))},"Export map"))),
    source,nodes,h("div",{class:"domain-grid"},
      h("section",{class:"card pad"},h("h2",{},"Contracts"),h("p",{class:"muted"},"Choose a contract to test it. Unlisted calls are blocked."),routes),form),
    h("p",{class:"muted small"},"Sandbox · Export to keep your work. Changes here never update a live policy."));
}
