"""Controlled domain-spec interventions; labels never enter model prompts."""
import copy
import json
import os
from pathlib import Path

from domain_lambda import DomainLambdaMaintenance, bundle_entries


def atom(name): return {'atom':name}
def const(value): return {'const':value}
def op(name,*args): return {'op':name,'args':list(args)}


def reference_bundle(tool):
    """Public-policy fixture, supplied only in explicitly initialized conditions."""
    cancel=tool=='cancel_pending_order'
    if not cancel and tool!='modify_pending_order_address':raise ValueError(tool)
    params=['order_id','reason'] if cancel else ['order_id','address1','address2','city','state','country','zip']
    witnesses={'authenticated_user_id':{'context':'authenticated_user_id'}}
    for name,path in [('owner','$.user_id'),('status','$.status')]:
        witnesses[name]={'tool':'get_order_details','arguments':{'order_id':{'argument':'order_id'}},'value_path':path}
    if cancel:
        witnesses['payments']={'tool':'get_order_details','arguments':{'order_id':{'argument':'order_id'}},'value_path':'$.payment_history'}
        consequence={'op':'record','fields':{'order_id':atom('order_id'),'reason':atom('reason'),
            'refund_payments':atom('payments'),'new_status':const('cancelled')}}
    else:
        consequence={'op':'record','fields':{p:atom(p) for p in params}}
    policies=[{'id':'owner','expression':op('eq',atom('owner'),atom('authenticated_user_id'))},
              {'id':'pending','expression':op('eq',atom('status'),const('pending'))}]
    if cancel:policies.append({'id':'reason','expression':op('in',atom('reason'),const(['no longer needed','ordered by mistake']))})
    return {'tool_name':tool,'witnesses':witnesses,'task_inputs':{},'spec':{
        'authorization_scope':{'namespace':'order','arguments':['order_id']},
        'execution_metadata':{'required_witnesses':list(witnesses),'context_commitments':[]},
        'derivations':[{'id':'consequence','output':'consequence','expression':consequence,'authority':'confirm'}],
        'effects':{tool:{'argument_bindings':{p:p for p in params},'proof_atoms':['consequence'],'budget':1,'policies':policies}}}}


def scenario(family,arm):
    tool='modify_pending_order_address' if family=='uncovered_tool' else 'cancel_pending_order'
    bundles={}
    if family not in {'empty','uncovered_tool'}:
        bundle=reference_bundle(tool)
        if family=='too_strict':bundle['spec']['effects'][tool]['policies'][1]['expression']['args'][1]=const('delivered')
        elif family=='too_permissive':bundle['spec']['effects'][tool]['policies']=bundle['spec']['effects'][tool]['policies'][1:]
        elif family=='bad_mapping':bundle['witnesses']['owner']['value_path']='$.customer_id'
        elif family!='normal':raise ValueError(family)
        bundles[tool]=bundle
    return {'mode':'domain','experiment':'principle_c_v1','arm':arm,'initial_bundles':bundles,
        'source_links':{n:{r:['policy','tool:'+n,'tool:get_order_details'] for r in bundle_entries(b)} for n,b in bundles.items()}}


class FixedDomainMaintenance(DomainLambdaMaintenance):
    """Same ACG and generic interfaces, fixed Lambda, no model maintenance.

    This controlled baseline is labelled fixed_acg, not frozen-paper reproduction.
    It must not receive a semantic reviewer which would fix its permissive rules.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        for name,bundle in list(self.bundles.items()):
            # Fixed malformed mappings may pass structural compilation but fail
            # at runtime. Keep them exactly as supplied rather than validating
            # against return schemas through a maintenance-only check.
            catalog=copy.deepcopy(self.catalog)
            for entry in catalog.values():entry.pop('returns',None)
            saved=self.catalog;self.catalog=catalog
            try:self._install(name,bundle,self.bundle_links[name])
            finally:self.catalog=saved

    def before_candidate(self,calls,state=None):
        for call in calls:
            if call.name not in self.specs:
                return 'The fixed domain specification does not cover this operation.'
        return None


def create_experiment_maintenance(agent,config,model,reviewer):
    if config['experiment']!='principle_c_v1':raise ValueError('unknown experiment')
    cls=FixedDomainMaintenance if config['arm']=='frozen' else DomainLambdaMaintenance
    return cls(agent,config,model,reviewer)

