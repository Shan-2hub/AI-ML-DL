"""LLM classifier with a constrained policy lookup tool and measured usage."""
import os,json
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
from harness import evaluate,LABELS,load_data
load_dotenv()
PRICE_IN=.15/1_000_000;PRICE_OUT=.60/1_000_000
class Agent:
    def __init__(self):
        key=os.getenv("OPENAI_API_KEY");self.client=OpenAI(api_key=key,timeout=45.0,max_retries=2) if key else None
        self.spend=0.;self.calls=0;self.token_in=0;self.token_out=0
    def lookup_policy(self,topic):
        policies={"billing":"Verify invoice and transaction details; never promise a refund.","bug":"Collect reproduction steps, app version and error details.","how-to":"Provide relevant setup or usage instructions."}
        return policies.get(topic,"No matching policy found.")
    def predict(self,text):
        if not self.client: raise RuntimeError("OPENAI_API_KEY missing. Configure local .env; never commit it.")
        tools=[{"type":"function","function":{"name":"lookup_policy","description":"Look up internal handling guidance","parameters":{"type":"object","properties":{"topic":{"type":"string","enum":LABELS}},"required":["topic"],"additionalProperties":False}}}]
        messages=[{"role":"system","content":'Classify into billing, bug, how-to. Use lookup_policy when helpful. Return JSON: {"label":"..."}.'},{"role":"user","content":text}]
        for _ in range(3):
            r=self.client.chat.completions.create(model=os.getenv("OPENAI_MODEL","gpt-4o-mini"),temperature=0,response_format={"type":"json_object"},tools=tools,messages=messages)
            self.calls+=1;self.token_in+=r.usage.prompt_tokens;self.token_out+=r.usage.completion_tokens
            self.spend+=r.usage.prompt_tokens*PRICE_IN+r.usage.completion_tokens*PRICE_OUT
            msg=r.choices[0].message
            if msg.tool_calls:
                messages.append({"role":"assistant","tool_calls":[tc.model_dump() for tc in msg.tool_calls]})
                for tc in msg.tool_calls:
                    args=json.loads(tc.function.arguments);messages.append({"role":"tool","tool_call_id":tc.id,"content":self.lookup_policy(args["topic"])})
                continue
            label=json.loads(msg.content or "{}").get("label");return label if label in LABELS else "how-to"
        return "how-to"
if __name__=="__main__":
    agent=Agent();_,_,test=load_data()
    if not agent.client: raise RuntimeError("OPENAI_API_KEY missing. Put it in local .env.")
    print(f"Starting LLM evaluation: {len(test)} test messages. Each message may require one or two API calls; please allow it to finish.",flush=True)
    result=evaluate("llm_agent",agent.predict)
    cost=round(agent.spend/len(test)*1000,6)
    result.update({"api_calls":agent.calls,"input_tokens":agent.token_in,"output_tokens":agent.token_out,"actual_usd_per_1k":cost,"usd_per_1k":cost,"cost_basis":"measured usage tokens"})
    Path("outputs/llm_agent_metrics.json").write_text(json.dumps(result,indent=2))
    Path("outputs/llm_cost.json").write_text(json.dumps({"total_spend_usd":round(agent.spend,8),"api_calls":agent.calls,"input_tokens":agent.token_in,"output_tokens":agent.token_out,"usd_per_1000_predictions":cost},indent=2))
    import pandas as pd
    files=list(Path("outputs").glob("*_metrics.json"))
    pd.DataFrame([json.loads(f.read_text()) for f in files]).to_csv("outputs/results.csv",index=False)
    print("\nFINAL LLM METRICS");print(json.dumps(result,indent=2))
