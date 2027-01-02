"""Run the browser calculator's own script in Node (with DOM stubs) and check user-facing results.

Covers audit findings 3, 9, 11, 12, 13, 41, 43 on the browser side.
"""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

HTML = Path(__file__).resolve().parents[1] / "docs" / "calculator.html"
CORE = HTML.with_name("estimator.js")
STUB = r'''
const mk=()=>new Proxy(function(){},{get:(t,k)=>{if(k==="classList")return{toggle(){},add(){},remove(){},contains(){return false}};if(k==="style"||k==="dataset")return{};if(k===Symbol.toPrimitive)return()=>"";if(k==="value")return t._v??"";if(k==="checked")return false;if(k in t)return t[k];return mk()},set:(t,k,v)=>{if(k==="value")t._v=v;t[k]=v;return true},apply:()=>mk()});
const ELS={};
globalThis.document={getElementById:id=>ELS[id]??=mk(),querySelector:()=>mk(),querySelectorAll:()=>[],addEventListener(){},documentElement:mk(),body:mk(),createElement:()=>mk()};
globalThis.window=globalThis;globalThis.addEventListener=()=>{};globalThis.matchMedia=()=>({matches:false,addEventListener(){}});
globalThis.requestAnimationFrame=()=>0;globalThis.localStorage={getItem(){return null},setItem(){}};globalThis.location={hash:"",search:""};globalThis.history={replaceState(){}};
globalThis.getComputedStyle=()=>({getPropertyValue:()=>""});globalThis.ResizeObserver=class{observe(){}};
const E=id=>document.getElementById(id);
const txt=id=>String(E(id).innerHTML).replace(/<[^>]+>/g," ").replace(/\s+/g," ");
const run=(input,q="0.70")=>{E("advInput").value=input;E("advQual").value=q;runAdvisor();return txt("advKpis")};
'''


@unittest.skipUnless(shutil.which("node"), "node binary not available")
class BrowserAdvisorTests(unittest.TestCase):
    def _node(self, body: str) -> dict:
        js = re.search(r"<script>\s*(.*?)\s*</script>", HTML.read_text(), re.S).group(1)
        js = CORE.read_text() + "\n" + js   # the page loads estimator.js first
        # Run inside the advisor's block scope, where MODELS, PROV, S and the advisor are visible.
        anchor = '$("advDemo").addEventListener'
        self.assertIn(anchor, js)
        js = js.replace(anchor, "{const OUT={};" + body + ";console.log('@@'+JSON.stringify(OUT))}\n" + anchor, 1)
        res = subprocess.run(["node", "-"], input=STUB + js,
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(res.returncode, 0, res.stderr[-2000:])
        line = next(l for l in res.stdout.splitlines() if l.startswith("@@"))
        return json.loads(line[2:])

    def test_combined_total_keeps_trimmed_tail(self):
        out = self._node('''
          let rows=[];for(let t=0;t<12;t++)rows.push(JSON.stringify({session_id:"s",model:"meta-llama/llama-3.1-8b-instruct",
            provider_name:"DeepInfra",native_tokens_prompt:100+10*t,native_tokens_completion:100}));
          OUT.k=run(rows.join("\\n"),"1");''')
        m = re.search(r"What you could cut [-−]([\d.]+)%", out["k"])
        self.assertGreater(float(m.group(1)), 20.0)

    def test_cap_and_shorter_context_are_not_added_up(self):
        out = self._node("""
          OUT.k=run(JSON.stringify({session_id:"s",model:"deepseek/deepseek-r1",provider_name:"DeepInfra",native_tokens_prompt:60000,
            native_tokens_cached:54000,native_tokens_completion:9000,native_tokens_reasoning:8000}),"1");OUT.l=String($("advList").innerHTML);""")
        self.assertRegex(out["k"], r"What you could cut [-−]0%")
        self.assertEqual(out["l"].count("Test first"), 2)

    def test_absent_cache_count_is_unknown_not_a_miss(self):
        out = self._node('''
          const rows=c=>{let r=[];for(let t=0;t<4;t++){const o={session_id:"s",model:"meta-llama/llama-3.3-70b-instruct",
            provider_name:"DeepInfra",native_tokens_prompt:6000+500*t,native_tokens_completion:200};
            if(c!==null)o.native_tokens_cached=c;r.push(JSON.stringify(o));}return r.join("\\n");};
          run(rows(0),"0");OUT.cold=String($("advList").innerHTML);
          run(rows(null),"0");OUT.unk=String($("advList").innerHTML);''')
        self.assertIn("Cache your prompts", out["cold"])
        self.assertNotIn("don’t say how much was cached", out["cold"])
        self.assertNotIn("Cache your prompts", out["unk"])
        self.assertIn("4 of 4 call(s) don’t say how much was cached", out["unk"])

    def test_imports(self):
        out = self._node('''
          OUT.env=run(JSON.stringify({data:{model:"meta-llama/llama-3.1-8b-instruct",provider_name:"DeepInfra",
            usage:{prompt_tokens:500,completion_tokens:200}}}));
          OUT.csv=run('model,note,prompt_tokens,completion_tokens\\nmeta-llama/llama-3.1-8b-instruct,"repair, then test",500,200\\n');
          OUT.bad=run("{bad json");
          OUT.prov=[advFindProv("").tag,advFindProv("Google").tag,advFindProv("Novita").tag];''')
        self.assertIn("1 calls", out["env"])
        self.assertIn("1 calls", out["csv"])
        self.assertEqual(out["bad"].strip(), "")
        self.assertEqual(out["prov"], ["unknown", "google-vertex", "unknown"])

    def test_served_model_gate(self):
        """Direct cloud presets mark models their dated catalogue does not offer; unchecked presets stay neutral."""
        out = self._node('''
          const mi=s=>MODELS.find(m=>m[1]===s),sto=PROV[PI("amazon-bedrock/eu-north-1")];
          OUT.llama=served(sto,mi("meta-llama/llama-3.3-70b-instruct"));
          OUT.glm=served(sto,mi("z-ai/glm-5"));
          OUT.di=served(PROV[PI("deepinfra")],mi("z-ai/glm-5"));
          OUT.hint=provHint(sto,mi("meta-llama/llama-3.3-70b-instruct"));
          OUT.note=provHint(PROV[PI("azure/global")],mi("deepseek/deepseek-r1"));
          OUT.opts=provOpts(mi("meta-llama/llama-3.3-70b-instruct"));''')
        self.assertIs(out["llama"], False)
        self.assertIs(out["glm"], True)
        self.assertIsNone(out["di"])
        self.assertIn("does not offer", out["hint"])
        self.assertIn("V3.2", out["note"])
        self.assertIn("Stockholm) (not offered)", out["opts"])

    def test_comparator_probability_matches_verdict(self):
        """Finding 3: the option with the higher displayed total is never the confident winner."""
        out = self._node('''
          const ia=MODELS.findIndex(m=>m[1]==="meta-llama/llama-3.3-70b-instruct"),
                ib=MODELS.findIndex(m=>m[1]==="meta-llama/llama-3.1-8b-instruct"),
                pa=PROV.findIndex(p=>p.tag==="azure/global"),pb=PROV.findIndex(p=>p.tag==="tenstorrent");
          Object.assign(S,{inp:1500,cac:0,out:500,tps:10,reg:"single_stream"});
          const a=evalOption(ia,pa,"auto",true),b=evalOption(ib,pb,"auto",true);
          OUT.ta=a.totMid;OUT.tb=b.totMid;OUT.p=pairedProbLower(a,b);''')
        if out["ta"] > out["tb"]:
            self.assertLess(out["p"], 0.5)
        else:
            self.assertGreater(out["p"], 0.5)


if __name__ == "__main__":
    unittest.main()
