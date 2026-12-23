"""One-command local evaluation; --with-llm opts into billable API calls."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument("--with-llm",action="store_true");args=p.parse_args()
commands=[[sys.executable,"harness.py"],[sys.executable,"m1_rules.py"],[sys.executable,"m2_classic.py"],[sys.executable,"m3_deep.py"]]
if args.with_llm: commands.append([sys.executable,"m4_agent.py"])
for cmd in commands: subprocess.run(cmd,cwd=ROOT,check=True)
print("Completed. See outputs/, confusion_matrices/ and traces/.")
