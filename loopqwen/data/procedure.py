"""Editable eight-position dial procedures, with an executable text reference."""
import hashlib
import itertools
import json
import random
import re
from collections import Counter

VALUES = tuple("ABCDEFGH")
HEADER = ("Each dial cycles A B C D E F G H and wraps around. Apply instructions in order. "
          "A disputed or unspecified setting is unknown. Answer with the final letter or unknown.\n")
FAMILIES = ("single", "neutral", "reverse", "double", "contradiction", "missing")


def execute(document):
    """Parse the delivered document. Each dial is an independent circular tape."""
    if not document.startswith(HEADER):
        raise ValueError("unrecognized dial procedure")
    current = {}
    for line in document[len(HEADER):].splitlines():
        name, op = line.rstrip(".").split(": ")
        if re.fullmatch(r"(?:set to|select) [A-H]", op):
            current[name] = op[-1]
        elif op == "setting disputed":
            current[name] = None
        elif match := re.fullmatch(r"(advance|retreat) (\d+)", op):
            if current.get(name) is not None:
                tape = VALUES if match[1] == "advance" else VALUES[::-1]
                positions = itertools.cycle(tape)
                for value in positions:
                    if value == current[name]:
                        break
                for _ in range(int(match[2])):
                    current[name] = next(positions)
        else:
            raise ValueError(line)
    return {name: value or "unknown" for name,value in current.items()}


def world(split, index, family):
    """Choose operands before rendering either edition or sampling a query."""
    rng = random.Random(f"procedure-p1/{split}/{index}/{family}")
    names = rng.sample(("Ash","Birch","Cedar","Elm","Hazel","Larch","Maple","Oak"),2)
    # Independent random source names put no world identifier in the prompt.
    base = [rng.randrange(8) for _ in names]
    shifts = [rng.choice((-3,-2,-1,1,2,3)) for _ in names]
    target = rng.randrange(2)
    sign = -1 if index % 2 else 1
    ops = [(i,"set",base[i]) for i in (0,1)]
    rng.shuffle(ops)
    order = [0,1]
    rng.shuffle(order)
    ops += [(i,"turn",shifts[i]) for i in order]
    old = [(v+s)%8 for v,s in zip(base,shifts)]
    new = old[:]
    amended = ops[:]
    if family in ("single","double","reverse","neutral"):
        for i in (range(2) if family=="double" else [target]):
            delta = {"single":sign,"double":sign,"reverse":-shifts[i],"neutral":8*sign}[family]
            amended.append((i,"turn",delta))
            new[i] = (new[i]+delta)%8
    elif family == "contradiction":
        amended.append((target,"dispute",0))
        new[target] = None
    elif family == "missing":
        amended = [row for row in ops if row[0] != target or row[1] != "set"]
        new[target] = None
    else:
        raise ValueError(family)

    verb = rng.choice(("select","set to"))
    docs, answers = [], []
    for instructions, expected in ((ops,old),(amended,new)):
        lines = []
        for i,op,v in instructions:
            clause = (f"{verb} {VALUES[v]}" if op=="set" else "setting disputed" if op=="dispute"
                      else f"{'advance' if v>0 else 'retreat'} {abs(v)}")
            lines.append(f"{names[i]}: {clause}.\n")
        doc = HEADER+"".join(lines)
        labels = [VALUES[n] if n is not None else "unknown" for n in expected]
        parsed = execute(doc)
        if labels != [parsed.get(name,"unknown") for name in names]:
            raise ValueError("text executor disagrees with arithmetic reference")
        docs.append(doc)
        answers.append(labels)
    wording = rng.choice(("Where does {} finish?","What is the final setting of {}?"))
    return dict(id=f"{split}-{family}-{index}", family=family,names=names,
                documents=docs, questions=[wording.format(n)+"\nAnswer:" for n in names],
                answers=answers, target=target)


def census():
    pairs = list(itertools.product(VALUES,repeat=2))
    one = sum((a,"A")==pair for pair in pairs for a in [pair[0]])
    two = sum(divmod(8*VALUES.index(a)+VALUES.index(b),8)==
              (VALUES.index(a),VALUES.index(b)) for a,b in pairs)
    checked = 0
    for a,b in pairs:
        for i,j in itertools.product(range(-7,8),repeat=2):
            doc = HEADER+f"P: select {a}.\nQ: select {b}.\n"
            for n,s in (("P",i),("Q",j)):
                doc += f"{n}: {'advance' if s>=0 else 'retreat'} {abs(s)}.\n"
            result=execute(doc)
            if [result["P"],result["Q"]] != [VALUES[(VALUES.index(a)+i)%8],VALUES[(VALUES.index(b)+j)%8]]:
                raise ValueError(doc)
            checked+=1
    return dict(pairs=len(pairs),one_symbol_complete=one,two_symbols_complete=two,
                exhaustive_text_checks=checked,
                reasoning="With fixed query-side information each message decodes to one pair. Thus m messages can recover at most m of the uniform 64 pairs. The explicit encoders attain both bounds.")
