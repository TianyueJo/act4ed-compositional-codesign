"""DRAFT metadata dispatcher for fresh-process cases; no simulator imports.

The seven-file runtime keeps the original phase-worker CLI. Actual physical
execution is delegated only to a separately frozen fresh driver. Missing pins
refuse preparation/execution; this file is not an ADOPTION or family gate.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

PROTOCOL='ev6'
BUNDLE_REL='work/evaluation_protocol_runtime_candidate_20261206_v6'
SHARED_REL='outputs/evaluation_ev6'


def require(ok,message):
    if not ok:raise RuntimeError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text())


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def load_driver(root,context):
    """Inspect frozen metadata before importing a separately pinned pure driver."""
    root=Path(root).resolve()
    runtime=context.get('operational_script',context.get('main_runtime'))
    digest=context.get('operational_sha256',context.get('main_runtime_sha256'))
    require(isinstance(runtime,str) and isinstance(digest,str),'Missing adopted main runtime pin')
    path=Path(runtime).resolve()
    require(root in path.parents and path.is_file() and sha(path)==digest,'Main runtime source differs')
    main=module('fresh_dispatch_main',path)
    pins=context.get('external_dependency_sha256')
    require(pins==main.EXTERNAL_DEPENDENCIES,'Main/driver dependency metadata differs')
    main.verify_external_dependencies(root,pins)
    relative=context.get('fresh_driver_relative',main.FRESH_DRIVER_REL)
    require(relative==main.FRESH_DRIVER_REL and relative in pins,'Unexpected fresh driver identity')
    return main,module('adopted_fresh_driver',root/relative)


def build_plan(root,phase,tid,spec_path,main_plan):
    """Keep the original main.write_eval interface; creates no files or processes."""
    require(phase.startswith(PROTOCOL+'_') and tid.startswith(PROTOCOL+'_'),'Old task identity refused')
    main,driver=load_driver(root,main_plan)
    require(main_plan.get('initialization_comparison_mode')==main.COMPARISON_MODE,
            'Undeclared statistical comparison mode in main plan')
    value=driver.build_plan(root,phase,tid,spec_path,main_plan)
    require(isinstance(value,dict) and value.get('protocol')==PROTOCOL
            and value.get('task_id')==tid and value.get('phase')==phase
            and value.get('comparison_mode')==main.COMPARISON_MODE,
            'Statistical driver plan identity/mode differs')
    relative=BUNDLE_REL+'/raw_evaluate.py'
    value=dict(value,dispatch_driver_relative=relative,dispatch_driver_sha256=sha(__file__),
               fresh_driver_relative=main.FRESH_DRIVER_REL,
               external_dependency_sha256=dict(main_plan['external_dependency_sha256']))
    value['source_sha256']=dict(value.get('source_sha256',{}),**{relative:sha(__file__)})
    return value


def execute(root,plan_path,expected):
    """The physical driver owns all cumulative case/raw accounting and cleanup."""
    root=Path(root).resolve();plan_path=Path(plan_path).resolve()
    require(root in plan_path.parents and isinstance(expected,str) and len(expected)==64
            and sha(plan_path)==expected,'External frozen physical plan SHA required')
    plan=read(plan_path)
    require(plan.get('protocol')==PROTOCOL and plan.get('dispatch_driver_relative')==BUNDLE_REL+'/raw_evaluate.py'
            and plan.get('dispatch_driver_sha256')==sha(__file__),'Dispatch runtime/protocol differs')
    main,driver=load_driver(root,plan)
    main.require_adoption(root)
    require(plan.get('comparison_mode')==main.COMPARISON_MODE,
            'Old strict initialization plan refused')
    require(main.gate_supports(root,plan['scope']),'No adopted evidence for this physical family')
    return driver.execute(root,plan_path,expected)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true')
    p.add_argument('--root',type=Path);p.add_argument('--plan',type=Path);p.add_argument('--plan-sha256')
    a=p.parse_args()
    if not a.execute:
        print(json.dumps({'status':'DRAFT_NOT_ADOPTED','protocol':PROTOCOL,
                          'production_ready':False,'environment_transitions':0}));return
    require(a.root is not None and a.plan is not None and a.plan_sha256,'Explicit root/plan/SHA required')
    execute(a.root,a.plan,a.plan_sha256)


if __name__=='__main__':main()
