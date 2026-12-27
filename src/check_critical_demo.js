/* DOM-independent unit test for the recorded-data playback logic.
 * This does not render the page or access an actual browser. */
const fs = require("fs");
const vm = require("vm");
const assert = require("assert/strict");
const html = fs.readFileSync(process.argv[2], "utf8");
const js = html.split("<script>")[1].split("</script>")[0];
const graphics = new Proxy({}, {get: () => () => {}, set: () => true});
class Element {
  constructor(tag="div") {
    this.tagName = tag; this.children = []; this.style = {};
    this.value = ""; this.textContent = ""; this.innerHTML = "";
    this.clientWidth = 800; this.clientHeight = 320;
  }
  replaceChildren(...children) {this.children = children;}
  appendChild(x) {this.children.push(x); return x;}
  append(...xs) {this.children.push(...xs);}
  insertRow() {return this.appendChild(new Element("tr"));}
  insertCell() {return this.appendChild(new Element("td"));}
  setAttribute() {}
  getContext() {return graphics;}
  click() {if (this.onclick) this.onclick();}
}
const elements = {};
const document = {
  getElementById(id) {return elements[id] ||= new Element();},
  createElement(tag) {return new Element(tag);}
};
let interval = null;
const context = vm.createContext({document, window: {addEventListener() {}}, devicePixelRatio: 1,
  setInterval(fn) {interval=fn; return 1;}, clearInterval() {interval=null;},
  setTimeout(fn) {fn();}, console});
vm.runInContext(js, context);
vm.runInContext(String.raw`
for (const r of DATA) {
  $("round").value=r.round; setRound();
  $("family").value=r.family; setFamily();
  $("seed").value=String(r.seed); setRun();
  for (const m of Object.keys(r.phases[0].methods)) {
    method=m;
    for (const p of r.phases) for (const t of p.seen) {
      setPhase(p.phase,t);
      if (Number($("progress").max)!==record().example.states.length-1) throw Error("progress mismatch");
      if ($("outcome").textContent!==(record().example.success?"成功":"失败")) throw Error("status mismatch");
      frame=record().example.states.length-1;
      draw();
      if (!$("status").innerHTML.includes(record().example.success?"该回合成功":"该回合失败")) throw Error("terminal mismatch");
    }
  }
}
setPhase(0,run.phases[0].task);
$("all").onclick();
`,context);
let ticks = 0;
while (interval && ticks++ < 250) interval();
assert(ticks < 250, "Sequence failed to terminate");
assert(vm.runInContext("phase===run.phases.length-1 && task===run.phases.at(-1).seen.at(-1)",context));
console.log("PASS: all recorded task/phase/method switches and final sequence");
