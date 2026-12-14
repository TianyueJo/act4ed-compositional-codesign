"""Finalize already-computed WP9 reports; no fitting, simulation or inference."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import re
import statistics

ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
OUT = ROOT / 'outputs/wp9_component_solver_20261207_v1'
WORK = ROOT / 'work/wp9_component_solver_20261207_v1'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def main():
    now = datetime.now(timezone.utc).isoformat()
    initial_manifest = OUT / 'MANIFEST_AT_CHOICE_FREEZE.json'
    if initial_manifest.exists():
        raise RuntimeError('Finalization is single-use; preserve existing outputs.')
    initial_manifest.write_bytes((OUT / 'MANIFEST.json').read_bytes())
    gate = read(OUT / 'FROZEN_CHOICES_RECEIPT.json')
    assert sha(Path(gate['choices_path'])) == gate['choices_sha256']
    assert sha(Path(gate['manifest_path'])) == gate['manifest_sha256']
    audit = read(OUT / 'FINAL_DATA_AND_FREEZE_AUDIT.json')

    # Export joint predictions and observations together without changing any choice.
    train = read(OUT / 'close_s7000/TRAIN_RESULTS.json')
    val = read(OUT / 'close_s7000/VAL_RESULTS.json')
    joint_rows = []
    for model, candidates in train['predictions'].items():
        for candidate, prediction in candidates.items():
            for i, query in enumerate(train['queries']):
                joint_rows.append(dict(model=model, candidate=candidate,
                    query_id=query['query_id'], D=query['duration_budget'],
                    C=query['contact_budget'], predicted_q=prediction['q'][i],
                    TRAIN_q=prediction['TRAIN_actual_q'][i],
                    VAL_q=val['actual_VAL_q_by_candidate'][candidate][i],
                    TRAIN_n=64, VAL_n=64))
    with (OUT / 'close_s7000/E4_predictions_with_measurements.csv').open('x') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(joint_rows[0]))
        writer.writeheader()
        writer.writerows(joint_rows)

    e5_rows = []
    for seed in (7000, 7001):
        rows = read(OUT / f'seed{seed}/E5_RESULTS.json')['rows']
        for m in (4, 6, 8, 12):
            for model in ('M0', 'K1', 'K3', 'K6'):
                selected = [r for r in rows if r['m'] == m and r['model'] == model]
                assert len(selected) == 50
                e5_rows.append(dict(seed=seed, m=m, model=model, subsets=50,
                    query_MAE_mean=statistics.mean(r['query_mae'] for r in selected),
                    reference_query_MAE_mean=statistics.mean(r['noise_query_mae'] for r in selected),
                    regret_mean=statistics.mean(r['regret'] for r in selected)))
    with (OUT / 'E5_SUMMARY.csv').open('x') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(e5_rows[0]))
        writer.writeheader()
        writer.writerows(e5_rows)

    readme = '''# WP9 结果入口

本轮 E0–E5 离线分析已完成：只用 CPU，新增仿真、训练、策略推理和 GPU 调用均为 0。两个 seed 并行，另有一个 Close 计算进程；每个 seed 的 1,000 次配对重采样分别耗时 24.90 和 25.32 秒。其余主要时间用于方法实现、数据核对、合同枚举和报告审查。

- [完整中文报告](REPORT_ZH.md) · [English report](REPORT_EN.md)
- [Close 结果的详细解读](CLOSE_FINAL_INTERPRETATION_ZH.md)
- [既有整链选择器：同网格的原正式结果](EXISTING_BASELINE_REFERENCE_ZH.md)
- [最终计数与冻结审查](FINAL_DATA_AND_FREEZE_AUDIT.md)
- [E5 汇总表](E5_SUMMARY.csv) · [Close 预测与实际结果合并表](close_s7000/E4_predictions_with_measurements.csv)

## 主要结果

| 留出组合的九预算平均概率误差 | 原生单技能核 M0 | 链内平均核 K1 |
|---|---:|---:|
| seed 7000 | 0.1486 | 0.0574 |
| seed 7001 | 0.1315 | 0.0631 |

两个 seed 的误差差异配对区间均支持 K1 更准；选择遗憾的差异区间仍跨 0，因此预定 H1 只获部分支持。更细接口没有稳定优势，K6 因样本不足全部回退到 K1。现有 VAL 仅测了候选子集，不能证明组件求解器能替代整链实测。

Close 的链内核在六个预算上全部选中实测最优的 C4（Gentle），原生核为三处；但固定 C4 也达到同样结果，不构成动态选配优势。链内核仍在六点全部高估 C3（Fast），平均高估 6.31 个百分点，原定“不再高估”的预测未成立。

名义下界合同在 seed 7000 全部弃权，seed 7001 只有不可评分的选择；可靠性分母为空，应报告未定义，不能写成 100%。Close 开度没有记录，K3 同样回退 K1，不能据此评价开度细分是否有用。

E5 中只用 4 个覆盖全部 O/P 的组合，K1 九预算平均误差为 0.0626 / 0.0678；用 12 个时为 0.0572 / 0.0640。有限样本的重抽样参考不是不可约误差界；落在参考范围内不证明模型等价。M0 另有固定原生组件数据，横轴 m 只计链内组合数量，不是各方法总测量预算匹配。全部 16 组合已实际测过，E5 没有真正节约已付测量成本。

## 阅读与复核范围

本次模型/选择在当前评分前冻结，但历史 VAL 已被人工查看，是回顾性检验。未测选择保留不可评分，旧、新 VAL 不混合。报告中 whole_chain_train_table 用匿名平局规则重算，与先前正式路线不完全相同；原路线另列链接，不替换本次选择。概率门槛、原生任务成功标准和已冻结预算不变。

输出包括七组 PNG/PDF、逐查询 CSV、全部重采样结果、冻结选择和输入哈希清单。MANIFEST.json 是最终清单；FROZEN_CHOICES_MANIFEST.json 与 MANIFEST_AT_CHOICE_FREEZE.json 保留评分前记录。
'''
    (OUT / 'README_ZH.md').write_text(readme)

    # Collect recorded input SHA maps. They include historical checkpoint provenance;
    # no checkpoint is deserialized or used for inference by this finalizer.
    inputs = {}

    def add(path, digest, evidence):
        path = str(path)
        if not path.startswith('/'):
            path = str(ROOT / path)
        item = inputs.setdefault(path, {'sha256_versions': [], 'evidence': []})
        if digest not in item['sha256_versions']:
            item['sha256_versions'].append(digest)
        if evidence not in item['evidence']:
            item['evidence'].append(evidence)

    def collect(value, evidence):
        if isinstance(value, dict):
            for key, member in value.items():
                if (isinstance(key, str) and '/' in key and isinstance(member, str)
                        and re.fullmatch('[0-9a-f]{64}', member)):
                    add(key, member, evidence)
                else:
                    collect(member, evidence)
            # Physical Close metadata has named task hashes, without file paths.
            if 'phase' in value and 'task_id' in value:
                result = ROOT / 'outputs/pipeline' / value['phase'] / 'results' / value['task_id']
                for basename in ('episodes.csv', 'stages.csv', 'handoffs.jsonl',
                                 'RAW_SUMMARY.json', 'COSTS.json', 'DONE.json'):
                    path = result / basename
                    if path.is_file():
                        add(path, sha(path), evidence + ':direct_Close_file_hash')
        elif isinstance(value, list):
            for member in value:
                collect(member, evidence)

    source_files = [OUT / 'PLAN.json'] + sorted((OUT / 'train_cache').glob('*.json'))
    source_files += [OUT / f'seed{s}/VAL_RESULTS.json' for s in (7000, 7001)]
    source_files += [OUT / 'close_s7000/VAL_RESULTS.json', OUT / 'REPORT_ARTIFACTS_MANIFEST.json']
    for path in source_files:
        collect(read(path), str(path.relative_to(OUT)))
    reference = (OUT / 'EXISTING_BASELINE_REFERENCE_ZH.md').read_text()
    for path, digest in re.findall(r'`((?:outputs|work)/[^`]+)`：`([0-9a-f]{64})`', reference):
        add(path, digest, 'EXISTING_BASELINE_REFERENCE_ZH.md')

    # Check deliverables and plot references; do not repeat experiment statistics.
    for name in ('REPORT_ZH.md', 'REPORT_EN.md', 'FINAL_DATA_AND_FREEZE_AUDIT.md',
                 'CLOSE_FINAL_INTERPRETATION_ZH.md', 'EXISTING_BASELINE_REFERENCE_ZH.md'):
        assert (OUT / name).is_file()
    for seed in (7000, 7001):
        for name in ('E1_metrics.csv', 'E1_bootstrap.json', 'E2_val_scores.csv',
                     'E3_contracts.csv', 'E5_learning_curve.csv'):
            assert (OUT / f'seed{seed}' / name).is_file()
    report_manifest = read(OUT / 'REPORT_ARTIFACTS_MANIFEST.json')
    # Renderer already verified hashes; verify the entire recorded file inventory here.
    for path, digest in report_manifest['input_sha256'].items():
        assert sha(Path(path)) == digest, path
    for png in OUT.glob('F*.png'):
        assert png.with_suffix('.pdf').is_file()
    assert len(list(OUT.glob('F*.png'))) == 7

    status = read(OUT / 'RUN_STATUS.json')
    assert status['statuses'] == {'seed7000': 0, 'seed7001': 0, 'close': 0}
    status.update(phase='COMPLETE_REPORTS_AND_AUDITS', completed_utc=now,
                  new_environment_interactions=0, new_policy_updates=0,
                  GPU_calls=0, new_policy_inference=0)
    (OUT / 'RUN_STATUS.json').write_text(json.dumps(status, indent=2) + '\n')
    boots = {str(s): {k: v for k, v in read(OUT / f'seed{s}/E1_bootstrap.json').items()
                       if k in ('requested', 'completed', 'seconds', 'seconds_cap', 'partial')}
             for s in (7000, 7001)}
    manifest = dict(protocol='wp9-final-report-manifest-v1', completed_utc=now,
        PLAN_sha256=sha(OUT / 'PLAN.json'), USER_PLAN_sha256=sha(OUT / 'USER_PLAN.md'),
        frozen_choices_receipt=gate, input_provenance_sha256=inputs,
        input_manifest_note='Recorded loader/dependency SHA maps plus directly hashed Close outcome files; historical checkpoint dependencies are provenance only, no weights are loaded by WP9.',
        code_sha256={str(p.relative_to(ROOT)): sha(p) for p in sorted(WORK.glob('*')) if p.is_file()},
        runtime=dict(CPU_only=True, BLAS_threads=1, parallel_seed_workers=2,
            parallel_Close_workers=1, data_audit_seconds=read(OUT / 'DATA_AUDIT.json')['elapsed_seconds'],
            E1_bootstrap=boots, Close_TRAIN=train['runtime'],
            scorer=status, overall_scope='Implementation, bounded tests, computation and reporting; no new training'),
        actual_new_costs=dict(environment_transitions=0, simulator_ticks=0, policy_inferences=0, updates=0, GPU_calls=0),
        historical_costs_are_reused_not_added=True,
        retrospective_VAL=True, scorable_VAL_only_new64=True,
        missing_candidates_not_imputed=True, formal_contract_certification=False,
        report_artifacts_manifest_sha256=sha(OUT / 'REPORT_ARTIFACTS_MANIFEST.json'),
        output_files={str(p.relative_to(OUT)):dict(bytes=p.stat().st_size,sha256=sha(p))
                      for p in sorted(OUT.rglob('*')) if p.is_file() and p.name != 'MANIFEST.json'})
    (OUT / 'MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(status='COMPLETE', input_paths=len(inputs),
        output_files=len(manifest['output_files']), manifest_sha256=sha(OUT / 'MANIFEST.json'),
        report_ZH_sha256=sha(OUT / 'REPORT_ZH.md'), new_Env=0), ensure_ascii=False))


if __name__ == '__main__':
    main()
