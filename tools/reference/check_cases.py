"""在固定环境中比对两次独立的 CPU 参考采集，只输出条数和摘要。"""

import argparse
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path

from case_sources import register_objects
from casebook import GENERATORS, UNITS, VERSION, candidate, describe, link
from evidence import ROOT, _approved_at, _instant, digest, load, resolve_output, verify_freeze
from samples import CHANNEL, SOURCES


def _read(root, private, number, scene, env):
    path = link(number, scene)
    directory = private if scene == 'yangquan' else root
    source = (directory / path.removeprefix('controlled:')).resolve()
    if not source.is_relative_to(directory):
        raise ValueError(f'参考路径越界：{path}')
    pack = load(source)
    expected = 'synthetic-v1' if scene == 'synthetic' else dict(
        files=SOURCES, first_line=2, length=64, channel=CHANNEL, unit='degC', quality_used=False)
    if (pack.keys() != {'environment', 'source', 'items'} or digest(pack['source']) != digest(expected)
            or pack['environment'] != env):
        raise ValueError(f'参考来源或环境不符：{path}')
    return pack


def check(root, private, env):
    public, private = resolve_output(root, private)
    book = load(public / f'rules/{VERSION}.json')
    stamp = _instant(book['frozen_at'])
    if not stamp or stamp > datetime.now(UTC):
        raise ValueError('采集须记录实际冻结时间')
    if book['approval'] is not None:
        if not _approved_at(book):
            raise ValueError('已归档规则与获批的摘要或审核记录不同')
        book['approval'] = None
    rules, tickets, counts = {}, {}, {}
    for number in GENERATORS:
        packs = {scene: _read(public, private, number, scene, env) for scene in UNITS}
        # 重新读生成器的声明，不从待验规则反推实际任务和计量单位。
        tickets[number] = describe(number, packs, import_module(GENERATORS[number]), rules)
        register_objects(number, tickets[number], private, packs['synthetic']['items'])
        counts[number] = [sum(len(v) for v in pack['items'].values()) for pack in packs.values()]
    if digest(candidate(tickets, rules, book['frozen_at'])) != digest(book):
        raise ValueError('按原件重建的输入、输出、任务或规则不符')
    return book, counts


def compare(first, second):
    # 两次采集时间独立，时间之外的任何变化都需先解释，不能挑一份签收。
    if digest(dict(first, frozen_at=None)) != digest(dict(second, frozen_at=None)):
        raise ValueError('两份参考或候选规则不一致')
    return digest({k: v for k, v in first.items() if k != 'approval'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--controlled', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--replay-controlled', type=Path, required=True)
    args = parser.parse_args()
    if args.output.samefile(args.replay) or args.controlled.samefile(args.replay_controlled):
        parser.error('两次采集必须分开保存')
    base = ROOT / 'evidence'
    verify_freeze(base)
    environment = load(base / 'references/synthetic.json')['environment']
    first, counts = check(args.output, args.controlled, environment)
    second, _ = check(args.replay, args.replay_controlled, environment)
    checksum = compare(first, second)
    for number, (public, controlled) in counts.items():
        print(f'#{number} 合成 {public}，受控 {controlled}')
    print(f'{VERSION} 两次独立采集一致，待批摘要 {checksum}')
