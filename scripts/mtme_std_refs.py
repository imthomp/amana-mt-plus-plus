"""Standard reference per (test set, pair) from mt-metrics-eval's meta_info.py, read with `ast`
(the downloaded file is never executed). Output: results/mtme_std_refs.json.
Usage: python -I mtme_std_refs.py <meta_info.py> <out.json>"""
import ast
import json
import sys


def std_ref_of(node, consts):
    """std_ref of a MetaInfo(...) call, a dataclasses.replace(X, std_ref=...) call, or a name."""
    if isinstance(node, ast.Name):
        return consts[node.id]
    if isinstance(node, ast.Call):
        fn = ast.unparse(node.func)
        for kw in node.keywords:
            if kw.arg == "std_ref":
                return ast.literal_eval(kw.value)
        if fn == "MetaInfo":
            return ast.literal_eval(node.args[0])
        if fn == "dataclasses.replace":
            return std_ref_of(node.args[0], consts)
    raise ValueError(ast.unparse(node))


def parse(text):
    tree = ast.parse(text)
    consts, data = {}, {}
    for st in tree.body:
        if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
            continue
        name, v = st.targets[0].id, st.value
        if isinstance(v, ast.Call) and ast.unparse(v.func) in ("MetaInfo", "dataclasses.replace"):
            consts[name] = std_ref_of(v, consts)
        elif isinstance(v, ast.Dict) and name.endswith("_DATA"):
            consts[name] = {ast.literal_eval(k): std_ref_of(x, consts) for k, x in zip(v.keys, v.values, strict=True)}
        elif name == "DATA":
            for k, x in zip(v.keys, v.values, strict=True):
                ts = ast.literal_eval(k)
                data[ts] = consts[x.id] if isinstance(x, ast.Name) else {
                    ast.literal_eval(lk): std_ref_of(lv, consts) for lk, lv in zip(x.keys, x.values, strict=True)}
    return data


if __name__ == "__main__":
    d = parse(open(sys.argv[1]).read())
    json.dump(d, open(sys.argv[2], "w"), indent=1, sort_keys=True)
    print({ts: sorted(set(v.values())) for ts, v in d.items()})
