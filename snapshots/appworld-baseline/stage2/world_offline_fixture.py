"""Synthetic public-contract responses for offline tests only."""
import json


def fake_review(messages):
    return dict(accepted=True,findings=[],covered_sources=list(json.loads(messages[1]["content"])["sources"]))


def fake_proposal(messages, read=None):
    if len(messages)==2:
        return {"queries":[dict(tool=t,target="*") for t in ["sources","upstream","downstream"]]}
    from domain_lambda import bundle_entries
    tool=json.loads(messages[1]["content"])["issue"]["tool"]
    sources=json.loads(messages[3]["content"])["query_results"][0]["result"]["sources"]
    api=json.loads(sources["tool:"+tool]["text"])
    params=api["parameters"]["properties"]
    binds={p:p for p in params}
    fields={p:{"atom":p} for p in params if not p.endswith("access_token")}
    fields["operation"]={"const":tool}
    b=dict(tool_name=tool,witnesses={},task_inputs={},spec=dict(
        authorization_scope=dict(namespace=api["path"],arguments=api["path_fields"]),
        execution_metadata=dict(required_witnesses=[],context_commitments=[]),
        derivations=[dict(id="describe",output="change",authority="confirm",expression=dict(op="record",fields=fields))],
        effects=dict(write=dict(argument_bindings=binds,budget=1,proof_atoms=["change"],policies=[]))))
    if read:
        b["witnesses"]["current"]=dict(tool=read,arguments={k:dict(argument=k) for k in ["payment_card_id","access_token"]},
                                      value_path="$.payment_card_id")
        b["spec"]["execution_metadata"]["required_witnesses"]=["current"]
        b["spec"]["effects"]["write"]["policies"]=[dict(id="same",expression=dict(op="eq",args=[dict(atom="current"),dict(atom="payment_card_id")]))]
        updates={"payment_card_id":{"const":-1}} if api["method"]=="DELETE" else {"card_name":{"atom":"card_name"}}
        b["predicted_transition"]=dict(collection=api["path"],key_argument="payment_card_id",field_updates=updates)
    evidence=["policy","tool:"+tool]
    return dict(proposal=dict(diagnosis="extend",evidence=evidence,bundle=b,source_links={k:evidence for k in bundle_entries(b)}))

