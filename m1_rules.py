"""Hand-authored keyword/regex baseline."""
import re
RULES=[(re.compile(r"\b(refund|invoice|charged|billing|payment|receipt|transaction|subscription|card|fee|balance)\b",re.I),"billing"),(re.compile(r"\b(error|crash|broken|500|not working|bug|fail|freeze|timeout|blank screen|corrupted|stuck|unavailable)\b",re.I),"bug"),(re.compile(r"\b(how do i|how to|where can i|tutorial|guide|instructions|steps|documentation|explain|configure|enable)\b",re.I),"how-to")]
RULE_COUNT=len(RULES)
def predict(text):
    for pattern,label in RULES:
        if pattern.search(text): return label
    return "how-to"
if __name__=="__main__":
    from harness import evaluate
    evaluate("rule_based",predict,extra={"rule_count":RULE_COUNT,"tuning_minutes":25})
