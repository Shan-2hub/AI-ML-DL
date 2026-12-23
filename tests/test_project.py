from pathlib import Path
from m1_rules import predict,RULE_COUNT
from harness import load_data,SEED

def test_dataset_and_split():
    df,train,test=load_data();assert len(df)>=400 and len(train)==480 and len(test)==120
    assert SEED==42 and train.label.value_counts().to_dict()=={'billing':160,'bug':160,'how-to':160}

def test_rule_categories():
    assert predict('I need a refund for an invoice')=='billing'
    assert predict('The app crashes with an error')=='bug'
    assert predict('How do I configure my account')=='how-to'
    assert RULE_COUNT==3

def test_policy_tool_and_guardrail_imports():
    from m4_agent import Agent
    a=Agent();assert a.lookup_policy('billing').startswith('Verify')
    assert a.lookup_policy('other')=='No matching policy found.'
