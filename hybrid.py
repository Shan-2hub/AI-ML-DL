"""Stretch router: decisive rules -> confident SVM -> optional LLM fallback."""
from m1_rules import RULES
from m2_classic import pipe
from m4_agent import Agent
from harness import evaluate
agent=Agent()
def predict(text):
    for pattern,label in RULES:
        if pattern.search(text): return label
    scores=pipe.decision_function([text])[0]
    if max(scores)>=.35: return pipe.classes_[scores.argmax()]
    if agent.client: return agent.predict(text)
    return pipe.predict([text])[0]
if __name__=="__main__": evaluate("hybrid_router",predict)
